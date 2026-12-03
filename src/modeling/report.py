"""Relatório legível e notebook do estudo; lê somente resultados de validação."""
import base64
import contextlib
import io
import json
import textwrap
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from src.data_loader import ROOT
from .experiment_tracker import registry, MODELS


def table(df):
    columns=list(df.columns); lines=['| '+' | '.join(map(str,columns))+' |','| '+' | '.join(['---']*len(columns))+' |']
    lines += ['| '+' | '.join(str(x) for x in row)+' |' for row in df.itertuples(index=False,name=None)]
    return '\n'.join(lines)


def create_report():
    folder=sorted((MODELS/'champions'/'logistic_regression').glob('run_*'))[-1]
    champs=json.loads((folder/'champions.json').read_text(encoding='utf-8'))
    comp=json.loads((folder/'baseline_vs_candidato.json').read_text(encoding='utf-8'))
    reg=registry(); reg=reg[reg.status=='concluido']
    lines=['# Regressão logística — estudo exploratório','',
           '## Objetivo e protocolo','Comparar regressão logística nos cenários A (aplicação completa), B (aplicação na população comportamental) e C (comportamental retrospectivo). Partições existentes preservadas; validação cruzada estratificada com cinco folds dentro do treino. O teste não foi avaliado ou usado para previsões.','',
           'Atributos dependentes de vocabulário são reconstruídos dentro de cada fold a partir de listas preservadas antes do ajuste. Imputação, escala e encoding são ajustados no treino de cada fold. Dados ausentes e intervalos respeitam as convenções da etapa 2. O modelo C não tem validação temporal prospectiva.','',
           '## Referências Dummy e baseline','DummyClassifier(prior) fornece ROC-AUC 0,5; a regressão logística usa L2, C=1, solver lbfgs e limiar 0,5. Métricas abaixo são da validação externa, sem calibração adicional.','']
    rows=[]
    for s in 'ABC':
        for kind in ['baseline','campeao']:
            x=comp[s][kind]; rows.append([s,kind,champs[s]['id'] if kind=='campeao' else 'LR01',*[round(x[k],4) for k in ['roc_auc','average_precision','accuracy','balanced_accuracy','precision','recall','f1','brier_score','log_loss']]])
    lines += [table(pd.DataFrame(rows,columns=['Cenário','Modelo','ID','ROC-AUC','AP','Acurácia','Bal. acc.','Precisão','Recall','F1','Brier','Log loss'])), '',
              'Average Precision (AP) e área trapezoidal sob Precision-Recall são diferentes; ambas estão nos arquivos de métricas. O limiar padrão pode ter recall baixo mesmo quando a ordenação por ROC-AUC melhora.','',
              '## Experimentos e otimização','Foram investigados pesos de classe, oversampling e undersampling no treino, remoção dirigida de redundâncias, ablação de dados digitais/credores, frequência mínima de categorias, L1, L2, Elastic Net e WoE com suavização. Uma busca aleatória de 30 configurações L2 por cenário variou C, peso de classe e frequência mínima de categorias, com pontuação por ROC-AUC no treino. As buscas completas e métricas por fold estão junto aos modelos.','',
              'Os modelos WoE calculam os mapeamentos e o IV dentro de cada fold, com suavização e agrupamento de raras; o encoding é supervisionado no próprio treino de cada fold e pode sobreajustar. IV de validação/teste não foi usado para seleção. Os coeficientes e mapeamentos são descritivos, não causais.','',
              'SMOTENC não foi executado: interpolar contagens, proporções e níveis CNAE poderia produzir registros incoerentes e não há um gerador com garantias para essas restrições. Seleção SelectKBest/RFE, WoE com encoding out-of-fold, todas as ablações de grupos, pesos 3 e 4 e uma busca condicional L1/Elastic Net mais ampla permanecem pendentes. A configuração C Elastic Net registrou avisos de não convergência e foi excluída da seleção.','',
              '## Melhores candidatos e comparação entre populações','A seleção preliminar considera candidatos em até 0,02 da maior ROC-AUC de validação; entre eles, retém os que ficam em até 0,01 da maior média de ROC-AUC em CV e escolhe o de maior validação, usando o desvio padrão como desempate. Os limiares são critérios heurísticos, não testes de significância. Como várias configurações foram comparadas na mesma validação, a estimativa pode estar otimista; não se trata de comparação definitiva entre algoritmos.','']
    woe_b=reg[(reg.experiment_id=='B_LR12_woe') & (reg.status=='concluido')]
    if len(woe_b):
        r=woe_b.iloc[-1]
        lines += [f"No cenário B, WoE teve ROC-AUC de validação {r.validation_roc_auc:.4f} e média CV {r.cv_roc_auc_mean:.4f}; o candidato escolhido teve validação {champs['B']['validacao_roc_auc']:.4f} e CV {champs['B']['cv_roc_auc']:.4f}. A diferença de validação não foi tomada isoladamente como decisiva.", '']
    bal_rows=[]
    for s in 'ABC':
        g=reg[(reg.scenario==s)&reg.experiment_id.str.contains('LR02|LR03|LR04',na=False)].sort_values('validation_roc_auc',ascending=False)
        if len(g):
            r=g.iloc[0]; bal_rows.append([s,r.experiment_id,round(r.cv_roc_auc_mean,4),round(r.validation_roc_auc,4),round(comp[s]['baseline']['roc_auc'],4)])
    lines += ['Melhor estratégia de balanceamento testada por ROC-AUC de validação, com baseline para referência:', '', table(pd.DataFrame(bal_rows,columns=['Cenário','Estratégia','ROC-AUC CV','ROC-AUC validação','Baseline validação'])), '', 'As tabelas comparativas locais em reports/experiments/logistic_regression registram as contagens efetivas das classes antes e depois da reamostragem, métricas e tempos para cada configuração.', '']
    champ_rows=[]
    for s in 'ABC':
        d=champs[s]; champ_rows.append([s,d['id'],f"{d['cv_roc_auc']:.4f} ± {d['cv_std']:.4f}",f"{d['validacao_roc_auc']:.4f}"])
        parameters=json.loads((Path(d['modelo']).parent/'parameters.json').read_text(encoding='utf-8'))
        lines += [f"Parâmetros registrados do candidato {s}: {json.dumps(parameters, ensure_ascii=False)}. Valores não especificados mantêm os padrões documentados do baseline.", '']
    lines += [table(pd.DataFrame(champ_rows,columns=['Cenário','Candidato','ROC-AUC CV média ± DP','ROC-AUC validação'])), '',
              f"O candidato A, aplicado sem retreino à validação da população B (n={champs['A_sobre_B']['n']}), obteve ROC-AUC {champs['A_sobre_B']['metricas_validacao']['roc_auc']:.4f}. B e C usam os mesmos clientes da validação. A diferença B–C é uma comparação retrospectiva associativa; não demonstra causalidade ou ganho prospectivo garantido.", '',
              '## Calibração e limiares','Sigmoid e isotonic foram ajustados com folds apenas no treino e avaliados na validação externa original. Isotonic pode sobreajustar devido ao baixo número de positivos no cenário comportamental. A escolha de calibração é separada da escolha da configuração preditiva.','']
    crows=[]
    for s in 'ABC':
        raw=comp[s]['campeao']; crows.append([s,'original',round(raw['brier_score'],4),round(raw['log_loss'],4),round(raw['roc_auc'],4)])
        for cal in champs[s]['calibracao']: crows.append([s,cal['method'],round(cal['brier'],4),round(cal['log_loss'],4),round(cal['roc_auc'],4)])
    lines += [table(pd.DataFrame(crows,columns=['Cenário','Calibração','Brier','Log loss','ROC-AUC'])), '',
              'Limiar é uma decisão operacional separada do modelo. A tabela mostra escolhas em previsões OOF de treino; as métricas dos limiares congelados na validação estão nos JSONs de reports/experiments/logistic_regression/thresholds. A seleção de hiperparâmetros anterior aos OOF não é avaliação aninhada e pode introduzir otimismo. Nenhum custo financeiro foi assumido.','']
    rows=[]
    for s in 'ABC':
        d=champs[s]['limiares']; rows.append([s,*[round(d[k],2) if d[k] is not None else 'não atingido' for k in ['f1','f2','balanced_accuracy','youden','recall_80']]])
    lines += [table(pd.DataFrame(rows,columns=['Cenário','Max F1','Max F2','Max bal. acc.','Youden','Recall ≥ 80%'])), '',
              'Mudar o limiar altera as classes previstas, mas não altera as probabilidades nem a ROC-AUC. Nenhum limiar foi declarado ideal para o negócio.','',
              '## Sobreajuste, estabilidade e interpretação','Médias e desvios por fold, curvas de aprendizado e diferenças entre treino e validação permitem investigar instabilidade. O conjunto C é pequeno e tem somente 25 positivos na validação; diferenças pequenas não são evidência conclusiva. Coeficientes são condicionais, dependem de escala e codificação e não indicam efeito causal. Com one-hot completo, a interpretação como categoria de referência exige cuidado.','',
              '## Limitações e próximos passos','As datas de score, do desfecho e da disponibilidade de atraso não constam da base. O cenário C é retrospectivo e pode conter vazamento temporal; a classificação de ativo em 30 dias não foi comprovada. A maioria dos clientes comportamentais tem três pedidos e a cobertura deve ser investigada. A análise da divergência dos segmentos de credores permanece pendente.','',
              'Antes do CatBoost, resolver o contrato temporal e de entrada, repetir o protocolo com vocabulários por fold, consolidar o conjunto de experimentos pendentes e preservar o teste para a comparação final entre algoritmos. O pipeline persistido recebe features determinísticas e listas auxiliares produzidas por data_preparation; uma interface geral de inferência a partir de dados brutos ainda precisa ser implementada e validada.','',
              '## Rastreabilidade','Os arquivos versionados em models/logistic_regression contêm pipelines, parâmetros, CV, probabilidades de validação e metadados. O índice central fica em reports/experiments/experiment_registry.csv; dados de IDs e probabilidades são locais e ignorados pelo Git. Figuras em reports/figures/logistic_regression. Scripts: python -m src.modeling.logistic_regression, python -m src.modeling.tuning, python -m src.modeling.consolidate e python -m src.modeling.visualizations. Os três últimos criam novas execuções; o primeiro reutiliza configurações compatíveis.','']
    bootstrap=ROOT/'reports/experiments/logistic_regression/bootstrap_validacao.json'
    if bootstrap.exists():
        b=json.loads(bootstrap.read_text(encoding='utf-8'))
        lines += ['## Incerteza na validação', 'Bootstrap estratificado com 1.000 reamostragens e IC percentil de 95%, condicionado aos candidatos já selecionados. Como a mesma validação também participou da seleção, esses intervalos não corrigem o viés de seleção nem substituem o teste final.', '']
        rows=[]
        for s in 'ABC': rows.append([s,round(b[s]['auc'],4),round(b[s]['ic95_percentil'][0],4),round(b[s]['ic95_percentil'][1],4),b[s]['n']])
        lines += [table(pd.DataFrame(rows,columns=['Cenário','ROC-AUC','IC 95% inferior','IC 95% superior','Clientes'])), '', f"A diferença pareada C menos B é {b['C_menos_B']['diferenca_auc']:.4f}, IC 95% [{b['C_menos_B']['ic95_percentil'][0]:.4f}, {b['C_menos_B']['ic95_percentil'][1]:.4f}]. É comparação retrospectiva na mesma validação e não prova causalidade nem validade prospectiva.", '']
    target=ROOT/'reports/relatorio_logistic_regression.md'; target.write_text('\n'.join(lines),encoding='utf-8')
    return target,lines,champs


def create_pdf(lines):
    target=ROOT/'reports/relatorio_logistic_regression.pdf'
    with PdfPages(target) as pdf:
        page=[]
        def flush():
            if not page: return
            fig=plt.figure(figsize=(8.27,11.69)); fig.text(.07,.96,'PRASO • Regressão logística • validação',fontsize=9,color='#235d85',weight='bold')
            fig.text(.07,.925,'\n'.join(page),family='DejaVu Sans Mono',fontsize=9,va='top',linespacing=1.35); pdf.savefig(fig); plt.close(fig); page.clear()
        for block in lines:
            for line in block.split('\n'):
                raw=line.replace('**','').replace('`','').lstrip('# ')
                for wrapped in (textwrap.wrap(raw,width=90,break_long_words=False,break_on_hyphens=False) or ['']):
                    if len(page)>=48: flush()
                    page.append(wrapped)
        flush()
        for scenario in 'ABC':
            for name in ['roc_validacao.png','calibracao.png','curvas_aprendizado.png']:
                p=ROOT/'reports/figures/logistic_regression'/scenario/name
                if p.exists():
                    fig=plt.figure(figsize=(8.27,11.69)); fig.text(.08,.94,f'Cenário {scenario} — {name.replace("_"," ").replace(".png","")}',fontsize=13,weight='bold'); ax=fig.add_axes([.07,.24,.86,.6]); ax.imshow(plt.imread(p)); ax.axis('off'); pdf.savefig(fig); plt.close(fig)
    return target


from .notebook05 import create_notebook


if __name__=='__main__':
    target,lines,champs=create_report(); print('Relatório:',target); print('PDF:',create_pdf(lines)); print('Notebook:',create_notebook(champs))
