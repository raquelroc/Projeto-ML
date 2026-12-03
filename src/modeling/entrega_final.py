"""Documenta a entrega a partir do congelamento e das previsões já calculadas.

Não treina modelos, não recalcula previsões e não altera a escolha pelo teste.
"""
import base64
import hashlib
import itertools
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,roc_curve
from src.data_loader import ROOT
from src.gerar_relatorio_integrado import Document

FINAL=ROOT/'reports/comparacao_modelos/final'
FIG=ROOT/'reports/figures/comparacao_modelos/final'
MARK='praso_entrega_final_2026'
TEST_FOCUS_MARK='praso_comparacao_teste_2026'


class FinalDocument(Document):
    def start(self,title,subtitle=''):
        super().start(title,subtitle)
        for item in self.fig.texts:
            if item.get_text().startswith('Estudo acadêmico • validação'):
                item.set_text(f'Entrega acadêmica • avaliação final congelada • página {self.page_num}')


def load():
    path=FINAL/'manifesto_congelado.json'; meta=json.loads(path.read_text(encoding='utf8'));status=json.loads((FINAL/'avaliacao.json').read_text(encoding='utf8'))
    if status['manifesto_sha256']!=hashlib.sha256(path.read_bytes()).hexdigest(): raise ValueError('Manifesto final foi alterado após avaliação.')
    test=pd.read_csv(FINAL/'metricas_teste.csv');validation=pd.read_csv(ROOT/'reports/comparacao_modelos/candidatos.csv')
    policies=pd.read_csv(FINAL/'politica_cortes_teste.csv');bands=pd.read_csv(FINAL/'politica_faixas_teste.csv')
    if set(test.modelo)!=set(c['modelo'] for c in meta['candidatos']): raise ValueError('Resultados não correspondem aos modelos congelados')
    joined=validation.merge(test,on=['cenario','modelo'],suffixes=('_validacao','_teste'),validate='one_to_one')
    return meta,status,joined,policies,bands


def paired_test(rows):
    results=[];rng=np.random.RandomState(42)
    for scenario in 'AC':
        main=rows[(rows.cenario==scenario)&rows.papel_validacao.eq('maior ROC-AUC média nos cinco folds')]
        for a,b in itertools.combinations(main.modelo,2):
            x=pd.read_csv(FINAL/'previsoes_locais'/f'{a}.csv').sort_values('id_cliente').reset_index(drop=True)
            y=pd.read_csv(FINAL/'previsoes_locais'/f'{b}.csv').sort_values('id_cliente').reset_index(drop=True)
            if not x[['id_cliente','alvo']].equals(y[['id_cliente','alvo']]): raise ValueError('Teste não pareado')
            labels=x.alvo.to_numpy();p=x.probabilidade.to_numpy();q=y.probabilidade.to_numpy();groups=[np.flatnonzero(labels==k) for k in (0,1)]
            diffs=[]
            for _ in range(1000):
                ix=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups]);diffs.append(roc_auc_score(labels[ix],p[ix])-roc_auc_score(labels[ix],q[ix]))
            lo,hi=np.percentile(diffs,[2.5,97.5]);results.append({'cenario':scenario,'modelo_a':a,'modelo_b':b,'diferenca_auc_a_menos_b':roc_auc_score(labels,p)-roc_auc_score(labels,q),'ic95_inferior':lo,'ic95_superior':hi,'n':len(labels),'positivos':int(labels.sum()),'reamostragens':1000})
    return pd.DataFrame(results)


def charts(meta,rows,bands):
    FIG.mkdir(parents=True,exist_ok=True); paths={}
    for scenario in 'AC':
        sub=rows[(rows.cenario==scenario)&rows.papel_validacao.eq('maior ROC-AUC média nos cinco folds')];y=np.arange(len(sub));fig,ax=plt.subplots(figsize=(9.6,3.8));h=.25
        ax.barh(y-h,sub.cv_roc_auc,height=h,label='CV no treino');ax.barh(y,sub.validacao_roc_auc,height=h,label='Validação');ax.barh(y+h,sub.roc_auc,height=h,label='Teste reservado')
        ax.errorbar(sub.cv_roc_auc,y-h,xerr=sub.cv_desvio,fmt='none',ecolor='black',capsize=3)
        ax.set(yticks=y,yticklabels=sub.modelo,xlim=(0,1),xlabel='ROC-AUC',title=f'Cenário {scenario} — comparação por partição');ax.invert_yaxis();ax.legend(loc='lower right');fig.tight_layout();path=FIG/f'auc_{scenario}.png';fig.savefig(path,dpi=150);plt.close(fig);paths['auc_'+scenario]=path
        fig,ax=plt.subplots(figsize=(7.5,4));
        for _,r in sub.iterrows():
            p=pd.read_csv(FINAL/'previsoes_locais'/f'{r.modelo}.csv');fpr,tpr,_=roc_curve(p.alvo,p.probabilidade);ax.plot(fpr,tpr,label=f'{r.modelo} ({r.roc_auc:.3f})')
        ax.plot([0,1],[0,1],':',color='gray');ax.set(xlabel='Taxa de falsos positivos',ylabel='Recall',title=f'Curvas ROC no teste — cenário {scenario}');ax.legend(fontsize=8);fig.tight_layout();path=FIG/f'roc_{scenario}.png';fig.savefig(path,dpi=150);plt.close(fig);paths['roc_'+scenario]=path
        counts=bands[bands.cenario==scenario];fig,ax=plt.subplots(figsize=(7.5,4));x=np.arange(len(counts));ax.bar(x,counts.nao_inadimplentes,color='#547da3',label='Não inadimplentes');ax.bar(x,counts.inadimplentes,bottom=counts.nao_inadimplentes,color='#d35d54',label='Inadimplentes');ax.set_xticks(x,['Fluxo padrão','Revisão','Prioritária']);ax.set(ylabel='Clientes no teste',title=f'Faixas congeladas — cenário {scenario}');ax.legend();fig.tight_layout();path=FIG/f'politica_{scenario}.png';fig.savefig(path,dpi=150);plt.close(fig);paths['politica_'+scenario]=path
        fig,axes=plt.subplots(1,2,figsize=(11.5,4)); yy=np.arange(len(sub)); h=.34
        axes[0].barh(yy-h/2,sub.roc_auc,height=h,label='ROC-AUC',color='#346b99');axes[0].barh(yy+h/2,sub.average_precision,height=h,label='Average Precision',color='#679b86');axes[0].set_yticks(yy,sub.algoritmo_validacao);axes[0].invert_yaxis();axes[0].set(xlim=(0,1),xlabel='Métrica no teste',title='Ordenação em todos os limiares');axes[0].legend(fontsize=8)
        axes[1].barh(yy-h/2,sub.precision,height=h,label='Precisão',color='#8b6ea8');axes[1].barh(yy+h/2,sub.recall,height=h,label='Recall',color='#d36c59');axes[1].set_yticks(yy,sub.algoritmo_validacao);axes[1].invert_yaxis();axes[1].set(xlim=(0,1),xlabel='Métrica no teste',title='Classificação no limiar 0,5');axes[1].legend(fontsize=8)
        fig.suptitle(f'Cenário {scenario}: comparação exclusiva no teste isolado');fig.tight_layout();path=FIG/f'teste_metricas_{scenario}.png';fig.savefig(path,dpi=150,bbox_inches='tight');plt.close(fig);paths['teste_metricas_'+scenario]=path
    return paths


def describe(s,meta,rows,policies,bands):
    c=meta['politica'][s];r=rows[rows.modelo==c['modelo']].iloc[0];low=policies[(policies.cenario==s)&policies.corte.eq('inferior')].iloc[0];high=policies[(policies.cenario==s)&policies.corte.eq('superior')].iloc[0]
    text=(f"Modelo selecionado antes do teste: {c['modelo']}. ROC-AUC CV {r.cv_roc_auc:.4f} ± {r.cv_desvio:.4f}; validação {r.validacao_roc_auc:.4f}; teste {r.roc_auc:.4f}, AP {r.average_precision:.4f}, Brier {r.brier_score:.4f}. "
          f"No teste com limiar 0,5: precisão {r.precision:.4f}, recall {r.recall:.4f}, acurácia {r.accuracy:.4f}. "
          f"A política simulada mantém os cortes {c['limiar_inferior']:.2f} e {c['limiar_superior']:.2f} fixados no treino: no corte inferior, recall {low.recall:.4f}, precisão {low.precision:.4f}, falsos negativos {int(low.fn)} e falsos positivos {int(low.fp)}; no corte superior, precisão {high.precision:.4f} e recall {high.recall:.4f}. A meta experimental de precisão de 60% não foi atingida no teste para o corte superior.")
    return text


def insert_test_focus(rows,pairs,paths):
    """Acrescenta um guia de teste sem remover nem substituir as células existentes."""
    path=ROOT/'notebooks/08_comparacao_modelos.ipynb';nb=json.loads(path.read_text(encoding='utf8'))
    if any(c.get('metadata',{}).get(TEST_FOCUS_MARK) for c in nb['cells']): return
    cells=[]
    def md(t):cells.append({'cell_type':'markdown','metadata':{TEST_FOCUS_MARK:True},'source':t.strip().splitlines(keepends=True)})
    def code(t,out):cells.append({'cell_type':'code','metadata':{TEST_FOCUS_MARK:True},'source':t.strip().splitlines(keepends=True),'execution_count':None,'outputs':[{'output_type':'stream','name':'stdout','text':out+'\n'}]})
    def img(k):
        p=paths[k];rel=p.relative_to(ROOT).as_posix();cells.append({'cell_type':'code','metadata':{TEST_FOCUS_MARK:True},'source':f'from IPython.display import display, Image\ndisplay(Image(filename=str(root / "{rel}")))'.splitlines(keepends=True),'execution_count':None,'outputs':[{'output_type':'display_data','metadata':{},'data':{'image/png':base64.b64encode(p.read_bytes()).decode('ascii'),'text/plain':'<Gráfico agregado>'}}]})
    md('''## Comparação dos algoritmos no conjunto de teste isolado

Esta é a comparação principal de generalização para a entrega. Os candidatos e limiares foram congelados antes da avaliação do teste; os modelos não foram ajustados com esses clientes. As tabelas e gráficos abaixo usam **somente o teste**, separadamente para aplicação (A) e comportamento (C). Em cada cenário, os três candidatos foram avaliados nos mesmos clientes.

**Papel das partições:** o treino ajusta os parâmetros; a validação cruzada usa folds de treino não vistos pelo ajuste daquele fold para apoiar escolhas, portanto não é a métrica de treino sobre os mesmos exemplos. A validação externa ajudou a analisar os experimentos. O teste isolado foi usado para avaliar os candidatos já congelados. Como seus resultados agora foram observados, uma nova escolha baseada neles precisaria de outra amostra independente.

O teste é separado por cliente, mas isso não garante que os dados comportamentais estivessem disponíveis antes do score. O cenário C continua retrospectivo e não comprova o requisito dos últimos 30 dias.''')
    cols=['cenario','algoritmo','modelo','n','roc_auc','average_precision','accuracy','precision','recall','f1','brier_score','log_loss']
    test=pd.read_csv(FINAL/'metricas_teste.csv');main=test[test.papel.eq('maior ROC-AUC média nos cinco folds')]
    code("from pathlib import Path\nimport pandas as pd\nroot = Path.cwd()\nif not (root / 'reports').exists(): root = root.parent\nteste = pd.read_csv(root / 'reports/comparacao_modelos/final/metricas_teste.csv')\ncolunas_teste = "+repr(cols)+"\nprincipais = teste[teste.papel == 'maior ROC-AUC média nos cinco folds']\nprint(principais[colunas_teste].round(4).to_string(index=False))",main[cols].round(4).to_string(index=False))
    md('''A tabela compara ROC-AUC e Average Precision para ordenação, Brier e log loss para probabilidades e, no limiar 0,5, acurácia, precisão, recall e F1. Brier e log loss são melhores quanto menores. Quando não há nenhum positivo previsto, a precisão é apresentada como zero pela convenção usada no cálculo; isso não significa que a ordenação ROC-AUC seja zero.''')
    for s,label in [('A','novos clientes'),('C','clientes com histórico')]:
        sub=main[main.cenario==s].sort_values('roc_auc',ascending=False);best=sub.iloc[0];count=int(best.n);positive=int(best.tp+best.fn)
        md(f'''### Teste isolado — cenário {s}: {label}

Entre as três configurações comparadas, **{best.modelo}** ({best.algoritmo}) teve a maior ROC-AUC observada no teste: **{best.roc_auc:.4f}**. Foram {count} clientes, dos quais {positive} inadimplentes. Isso descreve o resultado nesta amostra; não demonstra superioridade universal nem altera automaticamente o candidato congelado antes do teste.

No gráfico, cada barra é calculada exclusivamente no teste. Precisão e recall dependem do limiar 0,5; ROC-AUC e Average Precision resumem a ordenação em vários limiares.''')
        img('teste_metricas_'+s)
        subset=pairs[pairs.cenario==s];cross=int(((subset.ic95_inferior<=0)&(subset.ic95_superior>=0)).sum())
        md(f'''**Incerteza da comparação:** {cross} dos {len(subset)} intervalos bootstrap pareados para a diferença de ROC-AUC incluem zero. Os intervalos usam os mesmos clientes do teste e não provam igualdade. {'O teste comportamental tem apenas 18 inadimplentes, aumentando a incerteza.' if s=='C' else 'As diferenças observadas não garantem a mesma ordem em outra amostra.'}''')
        code(f"intervalos = pd.read_csv(root / 'reports/comparacao_modelos/final/comparacoes_pareadas_teste.csv')\nprint(intervalos[intervalos.cenario == '{s}'].round(4).to_string(index=False))",subset.round(4).to_string(index=False))
    md('''### Como usar a comparação sem perder a independência do teste

Os resultados do teste permitem comparar os candidatos previamente definidos. O Random Forest teve a maior ROC-AUC pontual nos dois cenários, mas a diferença em relação aos demais tem incerteza; em C, seu recall em 0,5 foi zero. As recomendações de CatBoost em A e regressão logística em C foram congeladas pela regra anterior de CV. Se o projeto optar por trocar essas recomendações depois de observar o teste, registre que essa é uma escolha pós-teste e avalie os novos finalistas em outra amostra independente antes de estimar seu desempenho final.''')
    nb['cells'][1:1]=cells;path.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf8')


def update_notebooks(meta,rows,policies,bands,pairs,paths):
    banner=('## Situação da entrega final\n\nOs candidatos de aplicação e comportamento foram congelados antes de uma avaliação do teste reservado. '
            'O [notebook 08](08_comparacao_modelos.ipynb) e `reports/relatorio_final_comparacao_praso.pdf` apresentam a comparação final e os requisitos. '
            'As referências ao teste “reservado” nas análises históricas abaixo descrevem o momento em que essas células foram produzidas. '
            'A avaliação final não autoriza reescolher modelos pelo teste; o modelo comportamental continua retrospectivo.')
    for name in ['05_logistic_regression.ipynb','06_catboost.ipynb','07_random_forest.ipynb']:
        path=ROOT/'notebooks'/name;nb=json.loads(path.read_text(encoding='utf8'))
        if any(c.get('metadata',{}).get(MARK)=='aviso' for c in nb['cells']): continue
        nb['cells'].insert(1,{'cell_type':'markdown','metadata':{MARK:'aviso'},'source':banner.splitlines(keepends=True)});path.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
    path=ROOT/'notebooks/08_comparacao_modelos.ipynb';nb=json.loads(path.read_text(encoding='utf8'))
    if any(c.get('metadata',{}).get(MARK)=='final' for c in nb['cells']):
        old='Para atualizar sem treinar novos modelos ou acessar teste: `python -m src.modeling.comparacao_tres_algoritmos`. A regeneração não sobrescreve um notebook existente sem a opção explícita `--refresh`.'
        new='Para atualizar o relatório e os gráficos da entrega: `python -m src.modeling.entrega_final`. O comando usa resultados já persistidos e não recalcula previsões de teste.'
        changed=False
        for cell in nb['cells']:
            if cell['cell_type']!='markdown': continue
            text=''.join(cell.get('source',[]))
            if old in text: cell['source']=text.replace(old,new).splitlines(keepends=True);changed=True
        if changed: path.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
        return
    first=''.join(nb['cells'][0]['source'])
    first=first.replace('Os resultados são preliminares: o CatBoost e algumas rodadas da floresta permanecem incompletos, e a validação já foi consultada nos estudos. As informações não permitem confirmar disponibilidade temporal dos dados de C, que é retrospectivo. O conjunto de teste continua reservado e não foi usado neste notebook.',
      'A entrega utiliza os modelos concluídos, congelados antes da avaliação do teste. Os estudos anteriores têm etapas não executadas; esta entrega não depende de concluí-las. O cenário C é retrospectivo e a disponibilidade temporal não foi comprovada. As seções históricas de validação abaixo mantêm suas ressalvas originais.')
    nb['cells'][0]['source']=first.splitlines(keepends=True)
    for cell in nb['cells'][1:]:
        if cell['cell_type']!='markdown': continue
        text=''.join(cell.get('source',[]))
        text=text.replace('referência provisória para aprofundamento','candidato selecionado antes do teste')
        text=text.replace('somente então autorizar a avaliação final no teste reservado','registrar as condições necessárias ao uso futuro; o teste desta entrega já foi avaliado para os modelos congelados')
        text=text.replace('O conjunto de teste continua reservado','O conjunto de teste estava reservado na época desta análise')
        cell['source']=text.splitlines(keepends=True)
    additions=[]
    def md(t): additions.append({'cell_type':'markdown','metadata':{MARK:'final'},'source':t.strip().splitlines(keepends=True)})
    def code(t,out): additions.append({'cell_type':'code','metadata':{MARK:'final'},'source':t.strip().splitlines(keepends=True),'execution_count':None,'outputs':[{'output_type':'stream','name':'stdout','text':out+'\n'}]})
    def img(key):
        p=paths[key];rel=p.relative_to(ROOT).as_posix();additions.append({'cell_type':'code','metadata':{MARK:'final'},'source':f'from IPython.display import display, Image\ndisplay(Image(filename=str(root / "{rel}")))'.splitlines(keepends=True),'execution_count':None,'outputs':[{'output_type':'display_data','metadata':{},'data':{'image/png':base64.b64encode(p.read_bytes()).decode('ascii'),'text/plain':'<Gráfico agregado>'}}]})
    md('''## Entrega final — requisitos e modelos escolhidos

Para a entrega acadêmica, os candidatos foram congelados pelo maior ROC-AUC médio nos folds dentro de cada família e, depois, pelo maior ROC-AUC CV entre famílias em cada cenário. O teste foi avaliado após esse congelamento; **não reescolhemos o modelo pelo maior valor de teste**. A tabela completa abaixo inclui os três algoritmos, a referência logística histórica e a ablação sem atrasos. As seções posteriores descrevem estudos e decisões anteriores ao teste.

| Requisito da especificação | Situação na entrega |
|---|---|
| Aplicação para novos clientes, sem pedidos | `A_CB01_baseline_native` usa atributos cadastrais/empresariais sem histórico de pedidos. A disponibilidade temporal individual desses atributos ainda precisa ser confirmada. |
| Comportamento de clientes com histórico | `C_LR13_tuned` combina cadastro e pedidos agregados por cliente, mas é um **protótipo retrospectivo**. |
| Cliente ativo: compra nos últimos 30 dias | **Não comprovado:** falta data de referência do score para verificar atividade nos 30 dias. Não apresente o modelo como validado especificamente nessa população. |
| Probabilidade de inadimplência | Os modelos produzem escores entre 0 e 1. A calibração prospectiva não foi demonstrada; o candidato C tem Brier elevado no teste e requer atenção. |
| Três algoritmos e ROC-AUC | Regressão logística, CatBoost e Random Forest foram comparados no mesmo cenário e partição; ROC-AUC é a métrica principal. |
| Inferência e política | Os pipelines dependem das features determinísticas e listas auxiliares do projeto; não há interface geral validada de dados brutos. Os cortes representam uma proposta acadêmica, não política aprovada. |''')
    cols=['cenario','algoritmo_validacao','modelo','cv_roc_auc','cv_desvio','validacao_roc_auc','roc_auc','average_precision','accuracy','precision','recall','brier_score','n']
    view=rows[cols].round(4)
    code("from pathlib import Path\nimport pandas as pd\nroot = Path.cwd()\nif not (root / 'reports').exists(): root = root.parent\nfinal = pd.read_csv(root / 'reports/comparacao_modelos/final/comparacao_completa.csv')\ncolunas = "+repr(cols)+"\nprint(final[colunas].round(4).to_string(index=False))",view.to_string(index=False))
    for s in 'AC':
        main=rows[(rows.cenario==s)&rows.papel_validacao.eq('maior ROC-AUC média nos cinco folds')]; n=int(main.n.iloc[0]); positives=int(main.tp.iloc[0]+main.fn.iloc[0])
        md(f"### Cenário {s} — resultado final no teste\n\n"+describe(s,meta,rows,policies,bands)+f" O teste contém {n} clientes, sendo {positives} inadimplentes; principalmente em C, a amostra pequena limita a precisão das conclusões. Barras de CV mostram média e desvio dos folds.")
        img('auc_'+s);img('roc_'+s)
        subset=pairs[pairs.cenario==s]
        code(f"pareadas_teste = pd.read_csv(root / 'reports/comparacao_modelos/final/comparacoes_pareadas_teste.csv')\nprint(pareadas_teste[pareadas_teste.cenario == '{s}'].round(4).to_string(index=False))",subset.round(4).to_string(index=False))
        md('As diferenças pareadas usam os mesmos clientes do teste e bootstrap estratificado de 1.000 repetições. São descritivas e condicionadas aos modelos congelados; não use os intervalos ou a posição das barras para refazer a seleção.')
        img('politica_'+s)
    md('''### Política sugerida para apresentação

Para A, usar escore < 0,23 no fluxo padrão, de 0,23 a < 0,45 para revisão e ≥ 0,45 para revisão prioritária. Para C, os cortes são 0,45 e 0,66, com as mesmas ações, **apenas como simulação retrospectiva**. Não usar o escore isoladamente para recusa automática; os limiares não são universais nem necessariamente probabilidades calibradas. Se o histórico não estiver disponível ou não for temporalmente confiável, a alternativa é o fluxo de aplicação, condicionado à disponibilidade dos dados cadastrais.

Os cortes foram escolhidos no OOF antes do teste para explorar metas de recall e precisão. A precisão da faixa prioritária no teste foi inferior aos 60% pretendidos nos dois cenários; custos dos erros e capacidade de revisão não foram fornecidos. A política precisa ser revista e validada com a Praso em dados novos, não reotimizada neste teste.''')
    md('''### Interpretação da entrega

`A_RF20_tuning_03` teve ROC-AUC maior no teste de aplicação, e `C_RF20_tuning_19` teve ROC-AUC ligeiramente maior no teste comportamental. Isso é uma observação de teste, não uma troca automática: os candidatos foram congelados pela regra anterior, e diferenças pequenas precisam de incerteza e dados futuros. Para C, o Random Forest teve recall zero em 0,5; o CatBoost apresentou Brier menor que o logístico. Discriminação e qualidade probabilística são objetivos diferentes.

Para atender integralmente a especificação do modelo comportamental, obtenha datas do score, do alvo e da disponibilidade dos pagamentos; construa as features até o instante da decisão, selecione clientes com compra nos 30 dias anteriores e valide em outra amostra temporal. Para os dois modelos, confirme a disponibilidade dos dados no momento do uso e implemente o contrato de inferência a partir de dados brutos antes de uma implantação.''')
    nb['cells'][1:1]=additions;path.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf8')


def make_pdf(meta,rows,policies,bands,pairs,paths):
    output=ROOT/'reports/relatorio_final_comparacao_praso.pdf'
    with PdfPages(output,metadata={'Title':'Praso — relatório final de comparação','Author':'Projeto Praso • CIN0144'}) as pdf:
        d=FinalDocument(pdf);d.start('Praso — relatório final de comparação','Entrega acadêmica: teste avaliado após congelamento dos modelos')
        d.paragraph('Objetivo','Apresentar os modelos de aplicação para novos clientes e comportamento para clientes com histórico, comparar regressão logística, CatBoost e Random Forest e propor uma política acadêmica de revisão.')
        d.paragraph('Critério e integridade','Uma configuração por família e cenário foi selecionada pela maior ROC-AUC média nos cinco folds; a referência logística histórica e a ablação foram incluídas como apoio. O manifesto e os limiares foram congelados antes de calcular previsões no teste. O teste não foi usado para reescolher modelos.')
        d.paragraph('Modelo de aplicação','A_CB01_baseline_native é o candidato de aplicação selecionado: recebe cadastro e atributos empresariais, sem pedidos. Ainda é necessário confirmar disponibilidade temporal de cada atributo.')
        d.paragraph('Modelo comportamental','C_LR13_tuned combina cadastro e pedidos agregados por cliente. É candidato acadêmico retrospectivo; não foi validado prospectivamente e não se pode confirmar a atividade de compra nos 30 dias anteriores ao score.')
        d.paragraph('Requisito de 30 dias','A especificação define cliente ativo por compra nos últimos 30 dias. A extração não documenta uma data de referência do score nem a cronologia de disponibilidade do alvo e dos atrasos. Nenhum modelo comportamental salvo pode ser apresentado como comprovadamente aderente a esse requisito.')
        d.paragraph('Probabilidades e política','Os escores podem necessitar calibração e não devem ser interpretados automaticamente como probabilidades reais. A política é proposta para revisão humana e depende de custos de erro e capacidade da empresa; não é uma regra operacional aprovada.')
        for scenario in 'AC':
            sub=rows[(rows.cenario==scenario)&rows.papel_validacao.eq('maior ROC-AUC média nos cinco folds')].sort_values('roc_auc',ascending=False)
            best=sub.iloc[0];positive=int(best.tp+best.fn)
            d.start('Comparação no teste isolado — cenário '+scenario,'Avaliação dos candidatos definidos antes de consultar o teste')
            d.paragraph('Como interpretar',f"O teste contém {int(best.n)} clientes, dos quais {positive} inadimplentes. {best.modelo} teve a maior ROC-AUC pontual entre os três: {best.roc_auc:.4f}. O resultado descreve esta amostra; os intervalos pareados incluem zero e não comprovam superioridade. O cenário C é retrospectivo e tem somente 18 positivos.")
            for _,r in sub.iterrows():
                d.paragraph(r.algoritmo_validacao+' — '+r.modelo,f"ROC-AUC {r.roc_auc:.4f}; Average Precision {r.average_precision:.4f}; acurácia {r.accuracy:.4f}; precisão {r.precision:.4f}; recall {r.recall:.4f}; F1 {r.f1:.4f}; Brier {r.brier_score:.4f}; log loss {r.log_loss:.4f}. Precisão, recall, F1 e acurácia usam limiar 0,5; Brier e log loss são melhores quando menores.")
            d.image(base64.b64encode(paths['teste_metricas_'+scenario].read_bytes()).decode())
            d.paragraph('Seleção e independência','Os candidatos e limiares foram escolhidos antes do teste. Validação cruzada mede desempenho em folds retidos do treino, não desempenho nos mesmos registros usados no ajuste daquele fold. Trocar o finalista com base no teste observado configura escolha pós-teste e exige outra amostra independente para uma nova avaliação final.')
        for s in 'AC':
            d.start('Cenário '+s+' — comparação dos modelos','A: aplicação; C: comportamento retrospectivo')
            d.paragraph('Resultado do candidato congelado',describe(s,meta,rows,policies,bands))
            for _,r in rows[rows.cenario==s].iterrows():
                d.paragraph(r.modelo,f"{r.algoritmo_validacao}; {r.papel_validacao}. CV {r.cv_roc_auc:.4f} ± {r.cv_desvio:.4f}; validação ROC-AUC {r.validacao_roc_auc:.4f}; teste: ROC-AUC {r.roc_auc:.4f}, AP {r.average_precision:.4f}, acurácia {r.accuracy:.4f}, precisão {r.precision:.4f}, recall {r.recall:.4f}, F1 {r.f1:.4f}, Brier {r.brier_score:.4f}, log loss {r.log_loss:.4f}; n={int(r.n)}. Métricas de classe com limiar 0,5.")
            d.image(base64.b64encode(paths['auc_'+s].read_bytes()).decode());d.image(base64.b64encode(paths['roc_'+s].read_bytes()).decode())
            for _,r in pairs[pairs.cenario==s].iterrows():d.paragraph('Comparação pareada',f"{r.modelo_a} menos {r.modelo_b}: diferença ROC-AUC {r.diferenca_auc_a_menos_b:+.4f}, IC bootstrap 95% [{r.ic95_inferior:.4f}, {r.ic95_superior:.4f}]. São {int(r.n)} clientes, {int(r.positivos)} inadimplentes; não usar o teste para reescolher modelos.")
            d.start('Política acadêmica simulada — cenário '+s)
            d.image(base64.b64encode(paths['politica_'+s].read_bytes()).decode())
            for _,r in bands[bands.cenario==s].iterrows():d.paragraph(r.faixa,f"{int(r.n)} clientes no teste; {int(r.inadimplentes)} inadimplentes e {int(r.nao_inadimplentes)} não inadimplentes; taxa observada {r.taxa_observada:.4f}.")
        d.start('Síntese, critérios e limitações')
        d.paragraph('Por que não trocar pelo maior teste?','O Random Forest teve maior ROC-AUC pontual no teste em ambos os cenários entre os candidatos principais; a escolha, porém, foi congelada usando os folds antes de observar o teste. Trocar agora usaria o teste para seleção e exigiria outra avaliação independente.')
        d.paragraph('Trade-offs','No cenário C, o Random Forest teve recall zero no limiar 0,5; o CatBoost apresentou Brier menor que a regressão logística selecionada. ROC-AUC, identificação de inadimplentes e qualidade das probabilidades respondem perguntas diferentes.')
        d.paragraph('Política','A: escores abaixo de 0,23 seguem fluxo padrão, de 0,23 a abaixo de 0,45 recebem revisão, e a partir de 0,45 revisão prioritária. C: cortes de 0,45 e 0,66 apenas em simulação retrospectiva. Não recusar automaticamente; validar custos e capacidade de revisão com a empresa. A precisão do corte superior ficou abaixo de 60% no teste em ambos os cenários.')
        d.paragraph('Próximos passos reais','Obter datas e janela do alvo, reconstruir dados disponíveis antes do score, comprovar atividade nos 30 dias, validar calibração e desempenho em nova amostra temporal e implementar interface de inferência a partir de dados brutos. O teste de C tem somente 18 inadimplentes.')
        d.paragraph('Reprodutibilidade','Os caminhos dos modelos, versões, hashes e limiares estão em reports/comparacao_modelos/final/manifesto_congelado.json. O notebook 08 e os quadros agregados apresentam os resultados; previsões com identificadores permanecem locais.')
        d.close()
    return output


def main():
    notebook=ROOT/'notebooks/08_comparacao_modelos.ipynb'
    if notebook.exists():
        nb=json.loads(notebook.read_text(encoding='utf8'))
        if any(c.get('metadata',{}).get('praso_consolidacao_definitiva') for c in nb['cells']):
            raise RuntimeError('A consolidação definitiva já existe; preserve o notebook e o relatório consolidados.')
    meta,status,rows,policies,bands=load();pairs=paired_test(rows);pairs.to_csv(FINAL/'comparacoes_pareadas_teste.csv',index=False);rows.to_csv(FINAL/'comparacao_completa.csv',index=False)
    paths=charts(meta,rows,bands);pdf=make_pdf(meta,rows,policies,bands,pairs,paths);update_notebooks(meta,rows,policies,bands,pairs,paths);insert_test_focus(rows,pairs,paths)
    print('Relatório final e notebooks atualizados:',pdf)


if __name__=='__main__': main()
