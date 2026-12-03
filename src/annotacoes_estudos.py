"""Anota as mudanças de cada estudo sem alterar células de código ou resultados."""
import json
from pathlib import Path


ANNOTATIONS_04 = {
    '### 1.1. Como interpretar as partições': 'A mudança estudada é a restrição de população: aplicação completa versus clientes com pedidos. A divisão por cliente foi preservada; não há transformação ou ajuste de modelo nesta figura.',
    '### 3.1. Quantidade de credores observados': 'O texto de credores foi separado por vírgulas; repetições foram mantidas e ausências viraram listas vazias. Foram criados `qtd_credores_observados` e o indicador de ausência original. A documentação menciona até cinco, mas alguns textos produzem mais segmentos após o parsing.',
    '### 3.2. Repetições e diversidade de credores': 'A partir das mesmas listas foram criados `qtd_segmentos_credores` e `qtd_credores_repetidos` (ocorrências além da primeira). O estudo compara esses atributos com a contagem total, sem modificar a lista.',
    '### 3.3. Negativação da empresa e dos sócios': 'Contagens exatas originaram `tem_negativacao` e `tem_protesto`; o indicador dos sócios foi preservado como `socio_negativado`. A interação `empresa_e_socio_negativados` foi construída, e `total_restricoes` soma as duas contagens exatas.',
    '### 3.4. Restrições e inadimplência': 'A mudança em relação à distribuição anterior é adicionar o alvo e calcular, no treino, a proporção de inadimplentes dentro de cada grupo de negativação dos sócios. Não há ajuste de modelo neste estudo.',
    '### 3.5. Hierarquia de CNAE': 'O código anonimizado foi separado em divisão, grupo, classe e subclasse. Os níveis permanecem categorias textuais; não são associados a atividades econômicas oficiais nem convertidos em números contínuos.',
    '### 3.6. Disponibilidade de informações digitais': 'Foram criados indicadores antes de substituir ausências de iFood e Google Maps por 0 ou `"0"`. O gráfico mostra cobertura original, não presume presença real na plataforma.',
    '### 3.7. Município e concentração da amostra': 'O município categórico foi preservado e foi acrescentado `municipio_fortaleza`. Não foram inventados agrupamentos geográficos; o gráfico mostra frequências, não taxas de inadimplência.',
    '### 4.1. Quantidade de pedidos por cliente': 'Os pedidos fornecidos foram agrupados por cliente para criar `qtd_pedidos` e contagens de dias e de valores conhecidos/desconhecidos. Não foram estimados pedidos fora da extração.',
    '### 4.2. Pedidos classificáveis e desconhecidos': 'A faixa `(-100, 0]` foi classificada como em dia/antecipada e faixas estritamente positivas como atraso. Registros ambíguos ou ausentes permanecem desconhecidos; são contados separadamente.',
    '### 4.3. Proporção de pedidos atrasados': 'A feature divide o número de pedidos atrasados pelos classificáveis de cada cliente. Quando não existem pedidos classificáveis, o resultado permanece ausente; não se divide por todos os pedidos indiscriminadamente.',
    '### 4.4. Proporção de atrasos e inadimplência': 'A alteração em relação ao histograma anterior é separar a mesma proporção por classe do alvo no treino. Cada cliente tem um peso na análise; a comparação não é um modelo nem uma prova temporal.',
    '### 4.5. Maior faixa de valor observada': 'Foi selecionada a maior categoria de valor dentre os pedidos conhecidos. Os limites servem somente à ordenação das faixas; não se calcula ticket médio monetário ou ponto médio.',
    '### 4.6. Maior faixa de atraso observada': 'Foi selecionada a maior categoria de atraso conhecida por cliente usando a ordem natural dos intervalos. A categoria é preservada; não se estima o número exato de dias.',
    '### 4.7. Intervalos entre entregas em dias distintos': 'As datas reais de entrega foram ordenadas e dias repetidos foram consolidados. Calculam-se intervalos médios, medianos, mínimos e máximos; com menos de duas datas distintas, os intervalos permanecem ausentes.',
}

ANNOTATIONS_05 = {
    '## 3. Cenário A — clientes de aplicação': '''As configurações destacadas mudam uma escolha em relação ao baseline L2 (`C=1`, lbfgs, sem peso):

| Experimento | Mudança efetiva |
|---|---|
| D00 | `DummyClassifier(strategy="prior")`; referência de prevalência, sem regressão logística. |
| LR01 | Pipeline de referência: imputação, escala das quantitativas e one-hot; sem reamostragem. |
| LR02 balanced | Mantém o baseline e usa `class_weight="balanced"`, calculado em cada treino/fold. |
| LR07 rare 20 | Mantém o baseline e agrupa categorias abaixo de 20 registros em cada treino/fold. |
| LR12 WoE | Substitui one-hot por WoE supervisionado, com suavização 0,5 e mínimo de 10 ocorrências; valores contínuos recebem bins por quantis do treino. |
| LR13 tuned | Busca L2 de 30 configurações em CV; vencedor A: `C≈0,16396`, mínimo 10 e sem peso de classe. |

O WoE não usa encoding out-of-fold para as próprias linhas de ajuste; isso é uma limitação e pode sobreajustar.''',
    '## 4. Cenário B — aplicação nos clientes que têm pedidos': '''O estudo muda a população para os clientes com pedidos, sem adicionar atributos dos pedidos. As configurações apresentadas usam a mesma partição B/C:

| Experimento | Mudança efetiva frente ao baseline B |
|---|---|
| D00 / LR01 | Referência Dummy e baseline L2 (`C=1`), respectivamente. |
| LR10 L2 0,1 | Reduz `C` de 1 para 0,1, fortalecendo a regularização L2. |
| LR12 WoE | Troca o one-hot por WoE supervisionado, com bins e mapeamentos ajustados no treino do fold. |
| LR13 tuned | Busca L2 no treino B; vencedor: `C≈0,004866`, mínimo 20 e peso balanceado. |

A comparação A aplicado em B usa um modelo treinado em A, sem retreinamento; não é a mesma coisa que o modelo treinado em B.''',
    '## 5. Cenário C — clientes com histórico de pedidos': '''A mudança de população em relação a A acompanha a inclusão das features agregadas dos pedidos, mantendo os clientes e partições de B. Frente ao baseline C:

| Experimento | Mudança efetiva |
|---|---|
| D00 / LR01 | Referência Dummy e baseline L2 (`C=1`) com as features comportamentais. |
| LR10 L2 0,01 | Usa `C=0,01`, aumentando a força da regularização L2. |
| LR12 WoE + IV | Substitui one-hot por WoE e mantém atributos com IV de treino ≥ 0,02; bins, raras e IV são aprendidos em cada fold. |
| LR13 tuned | Busca L2 no treino C; vencedor: `C≈0,004866`, mínimo 20 e peso balanceado. |

Essas diferenças mostram configurações testadas, não asseguram que os atrasos estivessem disponíveis antes do score.''',
    '## 7. Calibração — a probabilidade é confiável?': 'A mudança aplicada ao candidato é acrescentar uma calibração sigmoid ou isotônica usando folds do treino; a versão original é a referência. A comparação é feita na validação externa, com distribuição original de classes. Calibração, seleção da configuração e limiar são escolhas distintas.',
    '## 8. Threshold — onde cortar a probabilidade?': 'A única mudança é o ponto de corte aplicado às mesmas probabilidades: 0,5 é a referência e os demais limiares são escolhidos em previsões OOF do treino. O estimador não é retreinado; ROC-AUC e probabilidades não mudam.',
}


def annotate(cells, name):
    mapping = ANNOTATIONS_04 if name.startswith('04_') else ANNOTATIONS_05 if name.startswith('05_') else {}
    result=[]
    for i, cell in enumerate(cells):
        result.append(cell)
        if cell.get('cell_type') != 'markdown': continue
        first=''.join(cell.get('source',[])).split('\n',1)[0].strip()
        if first not in mapping: continue
        next_text=''.join(cells[i+1].get('source',[])) if i+1 < len(cells) else ''
        if '<!-- mudancas-do-estudo -->' in next_text: continue
        text='<!-- mudancas-do-estudo -->\n**Mudança realizada neste estudo**\n\n'+mapping[first]
        result.append({'cell_type':'markdown','metadata':{},'source':text.splitlines(keepends=True)})
    return result


def update_current(root):
    for name in ('04_feature_engineering.ipynb','05_logistic_regression.ipynb'):
        path=Path(root)/'notebooks'/name
        notebook=json.loads(path.read_text(encoding='utf-8'))
        notebook['cells']=annotate(notebook['cells'],name)
        path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')


if __name__ == '__main__': update_current(Path(__file__).resolve().parents[1])
