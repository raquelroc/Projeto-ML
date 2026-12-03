"""Monta o notebook de leitura dos experimentos existentes, sem retreinar modelos."""
import base64
import contextlib
import io
import json
from pathlib import Path
import warnings
from unittest.mock import patch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.data_loader import ROOT


def create_notebook(champs=None):
    cells=[]
    env={'__name__':'__main__'}
    def md(text):
        cells.append({'cell_type':'markdown','metadata':{},'source':text.strip().splitlines(keepends=True)})
    def code(text):
        output=io.StringIO()
        with contextlib.redirect_stdout(output), warnings.catch_warnings(), patch.object(plt,'show'):
            warnings.simplefilter('ignore', category=FutureWarning)
            exec(compile(text,'05_logistic_regression.ipynb','exec'),env)
        outputs=[]
        if output.getvalue(): outputs.append({'output_type':'stream','name':'stdout','text':output.getvalue().splitlines(keepends=True)})
        for num in plt.get_fignums():
            image=io.BytesIO(); plt.figure(num).savefig(image,format='png',bbox_inches='tight',dpi=110)
            outputs.append({'output_type':'display_data','metadata':{},'data':{'image/png':base64.b64encode(image.getvalue()).decode('ascii'),'text/plain':'<Figura agregada>'}})
        plt.close('all')
        cells.append({'cell_type':'code','metadata':{},'source':text.strip().splitlines(keepends=True),'execution_count':sum(c['cell_type']=='code' for c in cells)+1,'outputs':outputs})

    md('''# 05 — Regressão logística: entendendo os experimentos

Este notebook apresenta uma **seleção dos estudos mais informativos** e indica onde estão todos os modelos salvos. Ele lê resultados já registrados: não treina novamente os modelos e não avalia o conjunto de teste.

Para cada estudo, distinguimos **pergunta**, **procedimento** e **resultado observado**. Os números são resultados de validação e geram evidências para comparação, mas não provam causalidade nem garantem desempenho futuro. O relatório e o registro completo permanecem disponíveis para consultar as demais configurações.''')

    md('''## 1. Quais dados e perguntas estão sendo comparados?

São **duas tabelas de features e três cenários**, não três tabelas independentes:

| Cenário | População | Informações | Pergunta |
|---|---|---|---|
| A — aplicação | 3.000 clientes | Cadastro, dados financeiros e comerciais; sem pedidos | Como o modelo funciona na população completa? |
| B — aplicação pareada | 664 clientes com pedidos | Apenas os atributos de aplicação | Como a aplicação funciona na população de C? |
| C — comportamental | Os mesmos 664 clientes de B | Aplicação e agregações dos pedidos | O histórico observado acrescenta informação nessa população? |

B é um recorte da tabela de aplicação, e não uma terceira tabela original. B e C usam os mesmos clientes em cada partição. O modelo treinado em A também é aplicado, sem retreino, à validação de B como comparação complementar.

**Limitação:** os dados não informam o instante do score nem quando os atrasos ficaram conhecidos. C é retrospectivo; comparar B e C não comprova efeito causal ou validade prospectiva.''')
    code('''from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

root = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "modeling").exists()), None)
if root is None: raise FileNotFoundError("Execute a partir da raiz do projeto ou de notebooks/.")
registro_path = root / "reports/experiments/experiment_registry.csv"
registro = pd.read_csv(registro_path)
arquivos = sorted((root / "models/logistic_regression/champions/logistic_regression").glob("run_*/champions.json"))
if not arquivos: raise FileNotFoundError("Manifesto de candidatos não encontrado; consulte o README.")
manifesto_path = arquivos[-1]
escolhidos = json.loads(manifesto_path.read_text(encoding="utf-8"))
metadados = json.loads((root / "data/processed/preprocessing_metadata.json").read_text(encoding="utf-8"))
plt.style.use("seaborn-v0_8-whitegrid")
pd.set_option("display.max_columns", 30)
print("Manifesto de candidatos:", manifesto_path.relative_to(root))
print("Execuções por algoritmo e status:\\n", registro.groupby(["algorithm", "status"]).size().to_string())''')

    md('''### 1.1. Treino, validação e teste

O treino ajusta os modelos e fornece os cinco folds para validação cruzada (CV). A **validação externa** compara os candidatos; a partição de teste continua reservada. Os vocabulários de credores e faixas, imputação, escala e codificação são reaprendidos em cada fold.

A tabela seguinte mostra apenas a composição das partições: ela não contém métricas de teste. Os clientes de B e C são os mesmos, inclusive em treino e validação.''')
    code('''for dataset, grupos in metadados["classes_particao"].items():
    t = pd.DataFrame.from_dict(grupos, orient="index").rename(columns={"0":"classe 0", "1":"classe 1"})
    t["total"] = t.sum(axis=1)
    print("\\n", dataset.upper(), "\\n", t.to_string())''')

    md('''## 2. Como ler as métricas

**ROC-AUC** mede a capacidade de ordenar clientes da classe 1 acima dos da classe 0; quanto maior, melhor. A média e o desvio da CV mostram variação entre folds, e a ROC-AUC de validação mede os mesmos modelos em clientes fora do treino. **Average Precision (AP)** resume precisão e recall ao variar o limiar e não é a mesma coisa que a área trapezoidal da curva PR.

**Precisão** responde quantos dos classificados como inadimplentes realmente são da classe 1; **recall** responde quantos inadimplentes foram identificados. F1 equilibra as duas. Essas métricas dependem do limiar; as tabelas a seguir usam **0,5**, salvo indicação contrária. **Brier** e **log loss** avaliam a qualidade das probabilidades: quanto menores, melhores. Uma métrica isolada não define o melhor modelo para o negócio.''')
    code('''def linha_experimento(experimento):
    linhas = registro[(registro["experiment_id"] == experimento) & registro["status"].isin(["concluido", "ressalva_convergencia"])]
    if linhas.empty: raise ValueError(f"Experimento não encontrado: {experimento}")
    return linhas.iloc[-1]

def comparar(ids):
    colunas = ["experiment_id", "cv_roc_auc_mean", "cv_roc_auc_std", "validation_roc_auc", "validation_average_precision", "validation_precision", "validation_recall", "validation_f1", "validation_brier_score"]
    tabela = pd.DataFrame([linha_experimento(i)[colunas] for i in ids]).copy()
    tabela.columns = ["Experimento", "CV média", "CV desvio", "ROC-AUC val.", "AP val.", "Precisão val.", "Recall val.", "F1 val.", "Brier val."]
    print(tabela.round(4).to_string(index=False))
    return tabela

def grafico_roc(tabela, titulo):
    fig, ax = plt.subplots(figsize=(10, max(4, len(tabela)*.6)))
    pos = np.arange(len(tabela)); ax.barh(pos, tabela["ROC-AUC val."], color="#4c72b0", label="Validação")
    ax.errorbar(tabela["CV média"], pos, xerr=tabela["CV desvio"], fmt="o", color="#c44e52", capsize=3, label="CV: média ± desvio")
    ax.set_yticks(pos, tabela["Experimento"]); ax.invert_yaxis(); ax.set_xlim(0, 1)
    ax.set_xlabel("ROC-AUC — maior é melhor"); ax.set_title(titulo); ax.legend(loc="lower right"); plt.tight_layout(); plt.show()

def grafico_precisao_recall(tabela, titulo):
    fig, ax = plt.subplots(figsize=(10, max(4, len(tabela)*.65)))
    pos = np.arange(len(tabela)); ax.barh(pos-.19, tabela["Precisão val."], height=.36, label="Precisão", color="#4c72b0")
    ax.barh(pos+.19, tabela["Recall val."], height=.36, label="Recall", color="#c44e52")
    ax.set_yticks(pos, tabela["Experimento"]); ax.invert_yaxis(); ax.set_xlim(0, 1)
    ax.set_xlabel("Métrica na validação com limiar 0,5"); ax.set_title(titulo); ax.legend(loc="lower right"); plt.tight_layout(); plt.show()''')

    md('''## 3. Cenário A — clientes de aplicação

### Pergunta e estudos escolhidos

- **Dummy:** referência que usa a prevalência do treino; sua ROC-AUC é 0,5.
- **Baseline:** regressão logística L2, `C=1`, sem balanceamento ou seleção.
- **Peso balanceado:** pergunta se aumentar a influência da classe minoritária melhora a identificação de inadimplentes.
- **Categorias raras 20:** agrupa categorias com menos de 20 ocorrências, aprendendo a regra em cada fold; é o candidato A registrado.
- **WoE:** testa uma representação supervisionada; os mapeamentos são ajustados somente no treino de cada fold e podem sobreajustar.
- **Busca L2:** compara o resultado da busca aleatória de hiperparâmetros no treino.

No gráfico, os pontos vermelhos mostram a média ± desvio da CV; as barras mostram a ROC-AUC externa. A distância entre os valores não é uma prova de superioridade.''')
    code('''ids_A = ["A_D00_prior", "A_LR01_baseline", "A_LR02_balanced", "A_LR07_rare_20", "A_LR12_woe", "A_LR13_tuned"]
tabela_A = comparar(ids_A)
grafico_roc(tabela_A, "Cenário A — ordenação de risco por experimento")''')
    md('''**O que os resultados mostram:** o agrupamento de categorias raras teve ROC-AUC de validação próxima à das melhores alternativas e foi escolhido por uma regra que também considera CV. O WoE apresentou média CV maior, mas não foi o selecionado pela regra registrada. Essas diferenças são pequenas e foram observadas após várias comparações na mesma validação; não demonstram que uma técnica vencerá em dados futuros.''')
    code('''grafico_precisao_recall(tabela_A, "Cenário A — precisão e recall no limiar 0,5")''')
    md('''**Por que olhar outra métrica?** No peso balanceado, o recall aumenta em relação ao baseline, mas a precisão diminui. É uma troca entre identificar mais inadimplentes e classificar mais não inadimplentes como inadimplentes. A escolha depende de uma política de decisão; os pesos testados não representam custos financeiros reais.''')

    md('''## 4. Cenário B — aplicação nos clientes que têm pedidos

### Pergunta e estudos escolhidos

Este cenário usa somente atributos de aplicação, como A, mas apenas nos mesmos clientes de C. O baseline, o candidato L2 (`C=0,1`), o WoE e a busca são comparados para investigar se regularização ou representação mudam o desempenho nessa população menor.

A seleção registrada primeiro considera modelos próximos ao maior valor de validação e, depois, exige média CV próxima da maior média desse grupo. Os limiares usados nessa regra são heurísticos e não são testes de significância.''')
    code('''ids_B = ["B_D00_prior", "B_LR01_baseline", "B_LR10_l2_01", "B_LR12_woe", "B_LR13_tuned"]
tabela_B = comparar(ids_B)
grafico_roc(tabela_B, "Cenário B — ordenação de risco por experimento")''')
    md('''**O que os resultados mostram:** o WoE teve ROC-AUC de validação maior que o L2 selecionado, mas média CV menor. O L2 foi escolhido pela regra registrada que combina proximidade ao melhor resultado de validação e média CV. Isso não prova que o L2 seja superior: a validação tem 111 clientes, dos quais 25 são inadimplentes, e a seleção compartilha essa mesma validação.''')
    code('''grafico_precisao_recall(tabela_B, "Cenário B — precisão e recall no limiar 0,5")
from pathlib import Path
arquivo_B = Path(escolhidos["B"]["modelo"]).parent / "metrics.json"
matriz_B = json.loads(arquivo_B.read_text(encoding="utf-8"))["validacao"]
print("Candidato B — VP:", matriz_B["tp"], "| FN:", matriz_B["fn"], "| FP:", matriz_B["fp"], "| VN:", matriz_B["tn"])''')
    md('''**Cuidado com precisão isolada:** no limiar 0,5, o candidato B identificou apenas um dos 25 inadimplentes da validação. A precisão de 100% decorre de uma única previsão positiva; o recall de 4% revela essa limitação. Um novo limiar deve ser analisado separadamente, sem usar o teste para escolhê-lo.''')

    md('''## 5. Cenário C — clientes com histórico de pedidos

### Pergunta e estudos escolhidos

Além dos atributos de aplicação, C acrescenta contagens, proporções, categorias de faixas e intervalos entre entregas. Comparamos o baseline, L2 mais forte, WoE com seleção por IV e o candidato da busca aleatória. A busca testou 30 configurações L2 no treino de cada cenário, com cinco folds.

O cenário C usa o histórico observado inteiro; sem as datas de score e disponibilidade dos atrasos, a boa ordenação retrospectiva pode conter vazamento temporal.''')
    code('''ids_C = ["C_D00_prior", "C_LR01_baseline", "C_LR10_l2_001", "C_LR12_woe_iv", "C_LR13_tuned"]
tabela_C = comparar(ids_C)
grafico_roc(tabela_C, "Cenário C — ordenação de risco por experimento")''')
    md('''**O que os resultados mostram:** a configuração otimizada ordenou melhor os clientes da validação que o baseline, mas seu Brier foi pior. Já outras configurações apresentaram probabilidades mais bem avaliadas por Brier e recall menor no limiar 0,5. Assim, a escolha da ordenação, da calibração e do limiar precisa ser analisada em etapas separadas.''')
    code('''grafico_precisao_recall(tabela_C, "Cenário C — precisão e recall no limiar 0,5")''')
    md('''**O que isso não prova:** uma ROC-AUC maior nesta validação não comprova que o modelo comportamental funcionará no instante real de concessão de crédito. Também não demonstra que atrasos causam inadimplência. É necessário reconstruir as features em uma janela anterior ao score quando essas datas estiverem disponíveis.''')

    md('''## 6. O histórico de pedidos acrescentou informação na população comum?

Comparamos B e C nos **mesmos 111 clientes de validação**. Incluímos também o modelo A aplicado a esses clientes, sem retreinamento. A diferença pareada entre B e C foi estimada por bootstrap estratificado com 1.000 reamostragens.

Essa comparação é condicional aos candidatos escolhidos na própria validação; o intervalo não corrige o viés da seleção de modelos e não transforma o estudo retrospectivo em prospectivo.''')
    code('''incerteza = json.loads((root / "reports/experiments/logistic_regression/bootstrap_validacao.json").read_text(encoding="utf-8"))
comparacao_pareada = pd.DataFrame({
    "Modelo": ["A aplicado em B", "B — aplicação pareada", "C — comportamental"],
    "ROC-AUC": [escolhidos["A_sobre_B"]["metricas_validacao"]["roc_auc"], escolhidos["B"]["validacao_roc_auc"], escolhidos["C"]["validacao_roc_auc"]]})
print(comparacao_pareada.round(4).to_string(index=False))
print("Diferença C − B e IC bootstrap:", incerteza["C_menos_B"])
fig, ax = plt.subplots(figsize=(9,4.3)); ax.barh(comparacao_pareada.Modelo, comparacao_pareada["ROC-AUC"], color=["#9aa6ad", "#4c72b0", "#c44e52"])
ax.set_xlim(0,1); ax.set_xlabel("ROC-AUC na mesma validação — 111 clientes"); ax.set_title("Comparação na população comportamental"); plt.tight_layout(); plt.show()''')
    md('''**Interpretação:** C obteve ROC-AUC maior que B nessa amostra comum. Isso sugere capacidade de ordenação adicional no estudo retrospectivo, mas não garante ganho prospectivo: os atrasos podem incluir informações posteriores ao momento em que o risco seria calculado. A também foi treinado em uma população maior que B, o que deve ser considerado na comparação.''')

    md('''## 7. Calibração — a probabilidade é confiável?

Os candidatos foram comparados em três versões: probabilidade original, calibração sigmoid e calibração isotônica. As calibrações foram ajustadas por folds de treino e avaliadas na validação externa; o conjunto de teste não foi usado.

O gráfico e a tabela comparam **Brier e log loss**, ambos melhores quando menores. Esses dois critérios podem ordenar os métodos de forma diferente. Isotonic é flexível e pode sobreajustar, especialmente com apenas 25 positivos na validação comportamental.''')
    code('''linhas_cal = []
for s in "ABC":
    caminho = Path(escolhidos[s]["modelo"]).parent
    original = json.loads((caminho / "metrics.json").read_text(encoding="utf-8"))["validacao"]
    linhas_cal.append({"cenário":s, "método":"original", "Brier":original["brier_score"], "log loss":original["log_loss"], "ROC-AUC":original["roc_auc"]})
    for item in escolhidos[s]["calibracao"]:
        linhas_cal.append({"cenário":s, "método":item["method"], "Brier":item["brier"], "log loss":item["log_loss"], "ROC-AUC":item["roc_auc"]})
calibracao = pd.DataFrame(linhas_cal)
print(calibracao.round(4).to_string(index=False))
dados_C = calibracao[calibracao["cenário"] == "C"]
fig, ax = plt.subplots(figsize=(8,4)); ax.bar(dados_C["método"], dados_C["Brier"], color="#4c72b0")
ax.set_ylabel("Brier na validação — menor é melhor"); ax.set_title("Cenário C — comparação de calibração"); plt.tight_layout(); plt.show()''')
    md('''**Leitura importante:** no cenário C, a versão isotônica apresentou o menor Brier entre as três, mas seu log loss foi pior que o da sigmoid e o da versão original. A sigmoid apresentou o menor log loss das três. Portanto, não há uma única vencedora em todas as métricas e o resultado deve ser interpretado com cautela devido ao tamanho da amostra e às comparações realizadas.''')
    code('''fig, ax = plt.subplots(figsize=(8,4)); ax.bar(dados_C["método"], dados_C["log loss"], color="#c44e52")
ax.set_ylabel("Log loss na validação — menor é melhor"); ax.set_title("Cenário C — outra perspectiva da calibração"); plt.tight_layout(); plt.show()''')

    md('''## 8. Threshold — onde cortar a probabilidade?

Com limiar 0,5, o cliente recebe classe 1 se sua probabilidade for pelo menos 50%. Outros limiares foram escolhidos usando previsões **out-of-fold do treino** para maximizar F1, F2 ou balanced accuracy, ou atingir recall de pelo menos 80%. A tabela mostra depois as métricas desses limiares congelados na validação.

Alterar o limiar muda as decisões de classificação, não muda as probabilidades nem melhora a ROC-AUC. Os limiares OOF não são totalmente aninhados em relação à seleção prévia de hiperparâmetros; podem estar otimistas. Nenhum custo financeiro foi assumido.''')
    code('''linhas_limiar = []
for s in "ABC":
    base = root / "reports/experiments/logistic_regression/thresholds" / s
    arquivo = sorted(base.glob("run_*/limiares_validacao.json"))[-1]
    info = json.loads(arquivo.read_text(encoding="utf-8"))
    original = json.loads((Path(escolhidos[s]["modelo"]).parent / "metrics.json").read_text(encoding="utf-8"))["validacao"]
    for nome, medida in [("padrão 0,5", original)] + list(info["metricas_validacao"].items()):
        linhas_limiar.append({"cenário":s, "critério":nome, "limiar":medida["threshold"], "precisão":medida["precision"], "recall":medida["recall"], "F1":medida["f1"], "FP":medida["fp"], "FN":medida["fn"]})
limiares = pd.DataFrame(linhas_limiar)
print(limiares.round(3).to_string(index=False))''')
    code('''b = limiares[(limiares["cenário"] == "B") & limiares["critério"].isin(["padrão 0,5", "f1", "f2"])].copy()
fig, ax = plt.subplots(figsize=(9,4)); pos=np.arange(len(b)); ax.bar(pos-.18,b["precisão"],width=.36,label="Precisão",color="#4c72b0"); ax.bar(pos+.18,b["recall"],width=.36,label="Recall",color="#c44e52")
ax.set_xticks(pos, [f"{crit}\\nlimiar={limiar:.2f}" for crit,limiar in zip(b["critério"], b["limiar"])]); ax.set_ylim(0,1); ax.set_ylabel("Métrica na validação"); ax.set_title("Cenário B — trade-off de limiares congelados"); ax.legend(); plt.tight_layout(); plt.show()''')
    md('''**Como usar o resultado:** a comparação mostra alternativas com diferentes quantidades de falsos positivos e falsos negativos. Ela não determina o limiar de negócio: esse passo depende de política de crédito e custos reais, que não foram fornecidos.''')

    md('''## 9. Quais modelos foram salvos e qual foi escolhido?

O manifesto abaixo aponta para os **três candidatos preditivos**, cada um com o pipeline completo da representação usada nos experimentos. O diretório de cada execução também contém `parameters.json`, `metrics.json`, resultados dos folds, coeficientes, nomes das features e probabilidades de validação quando aplicáveis. Os dados com IDs e probabilidades são locais e não devem ser publicados.

As variantes sigmoid e isotonic são modelos separados salvos em `models/logistic_regression/calibracao/`; um limiar é uma configuração associada ao modelo, não um arquivo binário adicional. O pipeline recebe atributos determinísticos e listas auxiliares preparadas pela infraestrutura do projeto: ainda não há uma interface geral validada para inferência diretamente dos dados brutos.''')
    code('''modelos = []
for s in "ABC":
    item = escolhidos[s]
    modelos.append({"cenário":s, "modelo":item["id"], "ROC-AUC CV":item["cv_roc_auc"], "desvio CV":item["cv_std"], "ROC-AUC validação":item["validacao_roc_auc"], "pipeline salvo":item["modelo"]})
print(pd.DataFrame(modelos).round(4).to_string(index=False))
print("\\nParâmetros registrados de cada candidato:")
for s in "ABC":
    arquivo = Path(escolhidos[s]["modelo"]).parent / "parameters.json"
    print(s, json.loads(arquivo.read_text(encoding="utf-8")))
print("\\nVersões calibradas associadas ao manifesto:")
for s in "ABC":
    for item in escolhidos[s]["calibracao"]: print(s, item["method"], item["path"])''')
    md('''### 9.1. Melhor em qual métrica?

A próxima tabela procura, **entre todas as regressões logísticas concluídas do respectivo cenário**, o maior valor de ROC-AUC, AP, precisão e recall e o menor Brier na validação. Empates são resolvidos pelo primeiro registro. Isso não transforma o vencedor de uma métrica em melhor modelo geral: precisão e recall usam limiar 0,5 e podem ser instáveis com poucos positivos; a escolha após múltiplas comparações é otimista.

O candidato registrado usa uma regra diferente, que considera a proximidade ao melhor valor de validação e a média CV. Por isso, o vencedor isolado em uma métrica pode não coincidir com o candidato do cenário.''')
    code('''concluidos = registro[(registro["algorithm"] == "LogisticRegression") & (registro["status"] == "concluido")].copy()
vencedores = []
for s in "ABC":
    grupo = concluidos[concluidos["scenario"] == s]
    for metrica, maior in [("validation_roc_auc",True), ("validation_average_precision",True), ("validation_precision",True), ("validation_recall",True), ("validation_brier_score",False)]:
        validos = grupo.dropna(subset=[metrica]); indice = validos[metrica].idxmax() if maior else validos[metrica].idxmin(); linha = validos.loc[indice]
        vencedores.append({"cenário":s, "métrica":metrica.replace("validation_", ""), "experimento":linha["experiment_id"], "valor":linha[metrica], "pipeline salvo":linha["model_path"]})
print(pd.DataFrame(vencedores).round(4).to_string(index=False))''')
    md('''### 9.2. Inventário completo de versões

O resumo indica quantas execuções existem por cenário, algoritmo e status. Para ver **todos os caminhos e métricas**, mude `mostrar_todos` para `True` e execute a célula. O registro inclui versões calibradas, falhas de persistência já corrigidas e a execução Elastic Net do cenário C com ressalva de convergência; uma falha não deve ser tratada como modelo concluído. Os candidatos apontados acima são referências, não cópias adicionais dos binários.''')
    code('''inventario = registro[["scenario", "algorithm", "experiment_id", "status", "validation_roc_auc", "validation_average_precision", "validation_brier_score", "model_path"]].copy()
print("Resumo das execuções:\\n", inventario.groupby(["scenario", "algorithm", "status"], dropna=False).size().to_string())
print("\\nRegistro completo:", registro_path.relative_to(root))
mostrar_todos = False  # Altere para True para listar todas as versões e seus caminhos.
if mostrar_todos: print(inventario.sort_values(["scenario", "algorithm", "experiment_id"]).to_string(index=False))''')

    from .tabela_metricas import EXPLICACAO, CODIGO
    md(EXPLICACAO)
    code(CODIGO)
    # O gerador executa fora do kernel; inclua também a representação rica no arquivo.
    cells[-1]['outputs'].append({'output_type':'display_data','metadata':{},'data':{'text/html':env['html_metricas'],'text/plain':env['tabela_metricas'].round(4).to_string(index=False, na_rep='—')}})

    from .notebook_candidatos import INTRO, MUDANCA, NOTA_GRAFICO, ESTUDOS, codigo
    md(INTRO)
    md(MUDANCA)
    for cenario in 'ABC':
        titulo, explicacao = ESTUDOS[cenario]
        md(titulo + '\n\n' + explicacao)
        md(NOTA_GRAFICO)
        code(codigo(cenario))

    md('''## 10. Conclusões e próximos passos

- **Aplicação:** o agrupamento de categorias raras foi selecionado; o ganho observado em ROC-AUC sobre o baseline foi pequeno e deve ser confirmado no teste reservado posteriormente.
- **População pareada:** WoE teve maior ROC-AUC de validação entre os estudos apresentados, enquanto o L2 registrado teve média CV maior e recall muito baixo em 0,5. A escolha depende de estabilidade, calibração e política de limiar.
- **Comportamental:** o candidato da busca obteve maior ROC-AUC na validação comum, mas a validade temporal não está comprovada. Sua escolha de calibração e limiar é separada.
- **Pendências:** seleção SelectKBest/RFE e outras ablações não foram concluídas; SMOTENC não foi aplicado sem garantia de coerência de atributos sintéticos. CatBoost e XGBoost ainda precisam ser estudados, e o teste não foi avaliado.

Os [relatórios](../reports/relatorio_logistic_regression.md) e as figuras em `reports/figures/logistic_regression/` preservam detalhes adicionais, curvas de aprendizado, calibração, limiares e coeficientes. Associações e coeficientes não são relações causais.''')

    from src.annotacoes_estudos import annotate
    cells=annotate(cells,'05_logistic_regression.ipynb')
    notebook={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},'nbformat':4,'nbformat_minor':4}
    path=ROOT/'notebooks/05_logistic_regression.ipynb'
    path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    return path


if __name__ == '__main__': print('Notebook atualizado:',create_notebook())
