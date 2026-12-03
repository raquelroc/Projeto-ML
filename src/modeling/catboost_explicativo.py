"""Gráficos, Markdown e PDF de CatBoost a partir de resultados salvos.

Não ajusta estimadores nem acessa previsões do conjunto de teste.
"""
import base64
import io
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from src.data_loader import ROOT
from src.gerar_relatorio_integrado import Document

REGISTRO=ROOT/'reports/experiments/experiment_registry.csv'
FIGURAS=ROOT/'reports/figures/catboost/explicativos'
PDF=ROOT/'reports/relatorio_catboost.pdf'
MARKER='praso_catboost_explicativo'
IDS={
 'A':['A_CB01_baseline_native','A_CB02_onehot'],
 'B':['B_CB01_baseline_native'],
 'C':['C_CB01_baseline_native','C_CB09_depth_4','C_CB15_sem_atraso'],
}
DESCRICOES={
 'A_CB01_baseline_native':'A: baseline nativo; 500 árvores, profundidade 6, taxa 0,03 e L2=3.',
 'A_CB02_onehot':'A: mesmos parâmetros principais, substituindo categorias nativas por one-hot externo.',
 'B_CB01_baseline_native':'B: baseline nativo de aplicação apenas nos clientes com pedidos.',
 'C_CB01_baseline_native':'C: baseline nativo com cadastro e histórico de pedidos observado.',
 'C_CB09_depth_4':'C: troca profundidade 6 por 4; preserva os demais parâmetros principais.',
 'C_CB15_sem_atraso':'C: exclui os atributos de atrasos e pagamentos em dia, mantendo os demais parâmetros.',
}


def dados():
    reg=pd.read_csv(REGISTRO)
    rows=reg[(reg.algorithm=='CatBoostClassifier')&(reg.status=='concluido')].copy()
    rows=rows.sort_values('created_utc').drop_duplicates('experiment_id',keep='last')
    missing=set(DESCRICOES)-set(rows.experiment_id)
    if missing: raise ValueError('Faltam experimentos concluídos para este relatório: '+', '.join(sorted(missing)))
    rows=rows.set_index('experiment_id',drop=False)
    pair_files=sorted((ROOT/'reports/experiments/catboost/comparacoes').glob('run_*/comparacao.json'))
    if not pair_files: raise FileNotFoundError('Comparação pareada não encontrada')
    paired=json.loads(pair_files[-1].read_text(encoding='utf-8'))
    if 'C_completo_menos_sem_atraso' not in paired: raise ValueError('Comparação pareada sem ablação não disponível')
    return rows,paired


def salvar(fig,nome):
    FIGURAS.mkdir(parents=True,exist_ok=True)
    fig.tight_layout(); path=FIGURAS/nome; fig.savefig(path,dpi=150,bbox_inches='tight'); plt.close(fig); return path


def gerar_figuras(r,paired):
    paths={}
    for scenario in ('A','B','C'):
        extras=r[(r.scenario==scenario)&(~r.experiment_id.isin(IDS[scenario]))].sort_values('validation_roc_auc',ascending=False).experiment_id.tolist()
        nomes=IDS[scenario]+extras[:4]; sub=r.loc[nomes]; y=np.arange(len(sub)); h=.26
        fig,ax=plt.subplots(figsize=(10,max(4,len(sub)*.85)))
        ax.barh(y-h,sub.validation_roc_auc,height=h,label='ROC-AUC validação',color='#4c72b0')
        ax.barh(y,sub.validation_average_precision,height=h,label='Average Precision validação',color='#55a868')
        ax.barh(y+h,sub.validation_recall,height=h,label='Recall validação (limiar 0,5)',color='#c44e52')
        ax.errorbar(sub.cv_roc_auc_mean,y-h,xerr=sub.cv_roc_auc_std,fmt='o',color='#1b2631',capsize=3,label='ROC-AUC CV: média ± desvio')
        ax.set_yticks(y,nomes); ax.invert_yaxis(); ax.set_xlim(0,1); ax.set_xlabel('Valor da métrica (0 a 1)'); ax.set_title(f'Cenário {scenario}: comparação no mesmo conjunto de validação')
        fig.legend(loc='lower center',bbox_to_anchor=(.5,0),ncol=2); fig.tight_layout(rect=(0,.12,1,1))
        paths['metricas_'+scenario]=FIGURAS/f'metricas_{scenario}.png'; FIGURAS.mkdir(parents=True,exist_ok=True); fig.savefig(paths['metricas_'+scenario],dpi=150,bbox_inches='tight'); plt.close(fig)
    b=r.loc['B_CB01_baseline_native']; mat=np.array([[int(b.validation_tn),int(b.validation_fp)],[int(b.validation_fn),int(b.validation_tp)]])
    fig,ax=plt.subplots(figsize=(6,4.6)); image=ax.imshow(mat,cmap='Blues',vmin=0,vmax=max(mat.max(),1))
    for i in range(2):
        for j in range(2): ax.text(j,i,str(mat[i,j]),ha='center',va='center',fontsize=18,color='white' if mat[i,j]>mat.max()*.55 else '#1b2631')
    ax.set_xticks([0,1],['Não inadimplente','Inadimplente']); ax.set_yticks([0,1],['Não inadimplente','Inadimplente'])
    ax.set(xlabel='Previsto com limiar 0,5',ylabel='Classe real',title='Cenário B — matriz de confusão na validação'); fig.colorbar(image,ax=ax); paths['confusao_B']=salvar(fig,'confusao_B.png')
    chaves=['A_aplicado_B','B','C','C_sem_atraso']; labels=['A aplicado em B','B — aplicação','C — completo','C — sem atrasos']
    fig,ax=plt.subplots(figsize=(9,4.4)); vals=[paired[k]['metricas']['roc_auc'] for k in chaves]; ax.barh(labels,vals,color=['#8c9aa3','#4c72b0','#c44e52','#e2a65a']); ax.invert_yaxis(); ax.set_xlim(0,1)
    for i,v in enumerate(vals): ax.text(v+.015,i,f'{v:.3f}',va='center')
    ax.set(xlabel='ROC-AUC na mesma validação (111 clientes)',title='Comparação pareada na população comportamental'); paths['pareada']=salvar(fig,'pareada.png')
    return paths


def dados_modelos(r):
    cols=['scenario','cv_roc_auc_mean','cv_roc_auc_std','validation_roc_auc','validation_average_precision','validation_accuracy','validation_precision','validation_recall','validation_f1','validation_brier_score','validation_log_loss']
    tabela=r.loc[:,cols].copy()
    tabela.index.name='modelo'; return tabela.round(4)


def inserir_notebook(r,paired,figuras):
    path=ROOT/'notebooks/06_catboost.ipynb'; n=json.loads(path.read_text(encoding='utf-8'))
    # Só removemos a seção gerada anteriormente, sem tocar nas células do usuário.
    original=[c for c in n['cells'] if not c.get('metadata',{}).get(MARKER)]
    if any('Guia detalhado dos resultados CatBoost' in ''.join(c.get('source',[])) for c in original):
        raise ValueError('Existe uma seção manual com o mesmo título; não foi sobrescrita.')
    novas=[]; count=max((c.get('execution_count') or 0 for c in original),default=0)
    def md(text): novas.append({'cell_type':'markdown','metadata':{MARKER:True},'source':text.strip().splitlines(keepends=True)})
    def tabela_code():
        nonlocal count
        text='''from pathlib import Path
import pandas as pd
registro_catboost = pd.read_csv(root / "reports/experiments/experiment_registry.csv")
modelos_catboost = registro_catboost[(registro_catboost.algorithm == "CatBoostClassifier") & (registro_catboost.status == "concluido")].copy()
colunas = ["scenario", "experiment_id", "cv_roc_auc_mean", "cv_roc_auc_std", "validation_roc_auc", "validation_average_precision", "validation_accuracy", "validation_precision", "validation_recall", "validation_f1", "validation_brier_score", "validation_log_loss"]
print(modelos_catboost[colunas].round(4).to_string(index=False))'''
        cols=['scenario','experiment_id','cv_roc_auc_mean','cv_roc_auc_std','validation_roc_auc','validation_average_precision','validation_accuracy','validation_precision','validation_recall','validation_f1','validation_brier_score','validation_log_loss']
        count+=1; rendered=r.reset_index(drop=True)[cols].round(4).to_string(index=False)+'\n'
        novas.append({'cell_type':'code','metadata':{MARKER:True},'source':text.splitlines(keepends=True),'execution_count':count,'outputs':[{'output_type':'stream','name':'stdout','text':rendered.splitlines(keepends=True)}]})
    def img(key):
        nonlocal count
        path=figuras[key]; relative=path.relative_to(ROOT).as_posix(); source=f'from IPython.display import display, Image\ndisplay(Image(filename=str(root / "{relative}")))'
        count+=1; novas.append({'cell_type':'code','metadata':{MARKER:True},'source':source.splitlines(keepends=True),'execution_count':count,'outputs':[{'output_type':'display_data','metadata':{},'data':{'image/png':base64.b64encode(path.read_bytes()).decode('ascii'),'text/plain':'<Gráfico agregado>'}}]})
    md('''## Guia detalhado dos resultados CatBoost

Este guia reúne os seis modelos persistidos e explica o que mudou em cada estudo. Ele consulta apenas métricas já salvas; não treina modelos nem usa o teste. B e C compartilham os mesmos 111 clientes de validação; A usa uma população diferente. Resultados de C são retrospectivos e podem conter vazamento temporal.''')
    md('''### Quais modelos foram produzidos?

| Modelo | População e mudança em relação ao baseline |
|---|---|
| `A_CB01_baseline_native` | Aplicação completa; CatBoost nativo, 500 árvores, profundidade 6, learning rate 0,03 e L2=3. |
| `A_CB02_onehot` | Mesmos parâmetros principais em A; categorias transformadas por one-hot externo. |
| `B_CB01_baseline_native` | Baseline nativo nos clientes com pedidos, usando apenas atributos de aplicação. |
| `C_CB01_baseline_native` | Baseline nativo nessa mesma população, acrescentando o histórico observado. |
| `C_CB09_depth_4` | Cenário C; profundidade reduzida de 6 para 4. |
| `C_CB15_sem_atraso` | Cenário C; removidos contagens, proporções, faixas e indicadores de atrasos ou pagamentos em dia. |

Cada execução concluída tem pipeline Joblib, modelo nativo `.cbm`, parâmetros, metadados, resultados por fold e probabilidades de validação em pastas locais. Os caminhos estão na seção “Modelos e artefatos persistidos”. A primeira tentativa de B foi interrompida sem métricas e não integra esta tabela; o baseline B foi reexecutado.''')
    md('''### Métricas: o que observar

ROC-AUC mede a ordenação de risco; AP resume precisão e recall ao variar o limiar. Acurácia, precisão, recall e F1 abaixo usam o limiar **0,5**. Brier e log loss avaliam probabilidades e são melhores quanto menores. A média e o desvio da CV descrevem os cinco folds de treino. Uma pontuação em uma métrica não prova que o modelo é o melhor em todas as outras.''')
    tabela_code()
    md(f'''### Cenário A — categorias nativas versus one-hot

**Pergunta:** a representação categórica altera o resultado? Ambos usam os mesmos parâmetros principais e a mesma validação; somente a representação muda. O nativo obteve ROC-AUC {r.loc['A_CB01_baseline_native','validation_roc_auc']:.4f} e AP {r.loc['A_CB01_baseline_native','validation_average_precision']:.4f}; o one-hot obteve {r.loc['A_CB02_onehot','validation_roc_auc']:.4f} e {r.loc['A_CB02_onehot','validation_average_precision']:.4f}. O one-hot gerou 668 colunas, contra 69 entradas nativas.

**Leitura:** o nativo foi superior nessas métricas nesta amostra, mas isso não demonstra superioridade universal. As barras mostram ROC-AUC, AP e recall; os pontos pretos mostram a ROC-AUC média da CV com seu desvio, e não um intervalo de confiança.''')
    img('metricas_A')
    md(f'''### Cenário B — a acurácia esconde um problema

O baseline obteve acurácia {r.loc['B_CB01_baseline_native','validation_accuracy']:.4f} e ROC-AUC {r.loc['B_CB01_baseline_native','validation_roc_auc']:.4f}, mas recall **zero** no limiar 0,5. A matriz mostra por quê: dos 25 inadimplentes de validação, nenhum foi identificado; houve ainda um falso positivo entre 86 não inadimplentes.

ROC-AUC diferente de zero é possível porque ela avalia a ordenação ao longo dos limiares; recall 0 descreve somente a decisão em 0,5. Isso não autoriza escolher outro limiar no teste nem definir uma política de crédito sem custos reais.''')
    img('metricas_B'); img('confusao_B')
    md(f'''### Cenário C — profundidade e atributos de atraso

O baseline completo obteve ROC-AUC de validação {r.loc['C_CB01_baseline_native','validation_roc_auc']:.4f}; com profundidade 4, {r.loc['C_CB09_depth_4','validation_roc_auc']:.4f}. As diferenças são pequenas diante da variação entre folds e não estabelecem uma profundidade ótima. Sem o grupo de atrasos e pagamentos em dia, a ROC-AUC foi {r.loc['C_CB15_sem_atraso','validation_roc_auc']:.4f}.

Na comparação pareada, a diferença completo menos sem atrasos foi {paired['C_completo_menos_sem_atraso']['diferenca_auc']:.4f}, com IC bootstrap de 95% [{paired['C_completo_menos_sem_atraso']['ic95_percentil'][0]:.4f}, {paired['C_completo_menos_sem_atraso']['ic95_percentil'][1]:.4f}]. Isso sugere dependência desse grupo de dados na amostra retrospectiva; não comprova causalidade nem elimina vazamento dos atributos restantes.''')
    img('metricas_C')
    md('''### Comparação na mesma população: A aplicado em B, B e C

O gráfico utiliza os mesmos 111 clientes da validação comportamental. A foi treinado na população completa e aplicado sem retreino; B usa somente aplicação nessa população; C acrescenta histórico, e a quarta barra remove o grupo de atrasos. A diferença de tamanho entre os treinos e a ausência de datas adequadas impedem atribuir diferenças exclusivamente a uma variável ou afirmar validade prospectiva.''')
    img('pareada')
    md('''### Importância e o que falta para decidir

A importância nativa do baseline A destaca idade do CNPJ, natureza jurídica, segmento, capital social e fonte, nesta ordem. O SHAP já exibido no notebook usa **30 clientes de treino**, em escala de raw score/log-odds; médias absolutas não indicam direção causal ou variação percentual de probabilidade.

O estudo ainda não escolheu candidatos finais de CatBoost. Pesos e reamostragem, categorias raras, early stopping em experimento completo, buscas amplas, seleção supervisionada, calibração, thresholds, importância por permutação e análises SHAP adicionais permanecem pendentes. Os resultados atuais não autorizam declarar um vencedor entre CatBoost e regressão logística; o teste continua reservado.''')
    pos=next((i for i,c in enumerate(original) if c['cell_type']=='markdown' and ''.join(c.get('source',[])).startswith('## Reproduzir')),len(original))
    n['cells']=original[:pos]+novas+original[pos:]
    path.write_text(json.dumps(n,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')


def pdf_detalhado(r,paired,paths):
    metrics=dados_modelos(r)
    with PdfPages(PDF,metadata={'Title':'CatBoost — modelos e resultados','Author':'Projeto Praso • CIN0144'}) as pdf:
        d=Document(pdf); d.start('CatBoost — modelos e resultados','Estudo parcial • dados de treino e validação')
        d.paragraph('Objetivo',f'Explicar os {len(r)} modelos CatBoost concluídos, suas diferenças, resultados e limitações. Foram usados os folds existentes; não há previsão ou métrica de teste. A comparação final entre algoritmos ainda não foi realizada.')
        d.paragraph('Duas finalidades e três cenários','A usa os 3.000 clientes e somente atributos de aplicação para novos clientes. B é um recorte de aplicação para os 664 clientes com pedidos e funciona como controle. C usa os mesmos clientes de B, acrescentando atributos dos pedidos observados. B e C compartilham 111 clientes de validação, dos quais 25 são inadimplentes.')
        d.paragraph('Limitação essencial','O modelo C é retrospectivo. Não existem as datas necessárias para confirmar se os atrasos estavam disponíveis antes do score ou para excluir vazamento temporal. Resultados não demonstram causalidade nem validade prospectiva.')
        d.paragraph('Como ler as métricas','ROC-AUC avalia ordenação; AP resume precisão e recall ao longo dos limiares. Acurácia, precisão, recall e F1 usam limiar 0,5. Brier e log loss medem qualidade probabilística e valores menores são melhores. CV indica média e desvio em cinco folds dentro do treino. O teste permanece reservado.')
        d.start('Modelos persistidos e transformações')
        for id in [x for s in 'ABC' for x in IDS[s]]: d.paragraph(id,DESCRICOES[id])
        from .catboost_notebook_progress import question
        for id in r.index:
            if id not in DESCRICOES:
                row=r.loc[id]
                d.paragraph(id, 'Pergunta: '+question(id)+' Configuração alterada em relação ao baseline: '+str(row.config)+'. Artefato: '+str(row.model_path))
        d.paragraph('Como os dados foram preparados','CNAE e intervalos permanecem categóricos textuais; numéricas não recebem escala. Ausências de categorias recebem marcação explícita. Vocabulários de credores e faixas são aprendidos no treino de cada fold. O pipeline depende de features determinísticas e listas auxiliares; a interface geral para inferência a partir de dados brutos ainda não foi validada.')
        d.paragraph('Arquivos e status','As execuções concluídas possuem pipeline Joblib, modelo nativo .cbm, parâmetros, metadados, folds e probabilidades de validação locais. Uma primeira tentativa de B foi interrompida sem métricas e depois refeita. Há uma cópia da versão de código usada no baseline A porque a regra de ablação foi corrigida depois.')
        for scenario in 'ABC':
            d.start(f'Cenário {scenario} — métricas e comparação')
            for id in r[r.scenario==scenario].index:
                row=r.loc[id]
                d.paragraph(id, f"CV ROC-AUC {row.cv_roc_auc_mean:.4f} ± {row.cv_roc_auc_std:.4f}; validação ROC-AUC {row.validation_roc_auc:.4f}; AP {row.validation_average_precision:.4f}; acurácia {row.validation_accuracy:.4f}; precisão {row.validation_precision:.4f}; recall {row.validation_recall:.4f}; F1 {row.validation_f1:.4f}; Brier {row.validation_brier_score:.4f}; log loss {row.validation_log_loss:.4f}. Limiar 0,5 para métricas de classe.")
                if id not in DESCRICOES:
                    baseline=r.loc[f'{scenario}_CB01_baseline_native']
                    d.paragraph('Leitura frente ao baseline',f"Diferença de ROC-AUC na CV {row.cv_roc_auc_mean-baseline.cv_roc_auc_mean:+.4f} e na validação {row.validation_roc_auc-baseline.validation_roc_auc:+.4f}; diferença de recall {row.validation_recall-baseline.validation_recall:+.4f} e de Brier {row.validation_brier_score-baseline.validation_brier_score:+.4f}. Para Brier, menor é melhor. Diferenças nesta amostra não comprovam superioridade geral.")
            d.image(base64.b64encode(paths['metricas_'+scenario].read_bytes()).decode('ascii'))
            if scenario=='A':
                d.paragraph('Interpretação','A representação nativa teve maior ROC-AUC e AP de validação que one-hot nesta amostra. O one-hot produziu 668 colunas, contra 69 entradas nativas. Tempos medidos refletem o ambiente e não demonstram uma regra universal.')
            elif scenario=='B':
                d.paragraph('Interpretação','Acurácia de 76,58% convive com recall zero: nenhum dos 25 inadimplentes foi identificado no limiar 0,5. A ROC-AUC de 0,6312 descreve a ordenação em todos os limiares, não o recall desse ponto.')
            else:
                d.paragraph('Interpretação','Profundidade 4 produziu resultado próximo ao baseline, sem evidência de profundidade ótima. A ablação sem atrasos caiu em ROC-AUC, mas não demonstra causalidade nem que os demais atributos estejam livres de vazamento.')
        d.start('Cenário B — acurácia e erros')
        d.image(base64.b64encode(paths['confusao_B'].read_bytes()).decode('ascii'))
        d.paragraph('Resultado','Dos 25 inadimplentes, 25 foram falsos negativos e nenhum foi detectado. Entre 86 não inadimplentes, houve 85 verdadeiros negativos e um falso positivo. Os números pertencem à validação, com limiar 0,5.')
        d.paragraph('Implicação','Não selecionar o modelo por acurácia isolada. Limiares e custos de negócio exigem análise posterior no treino/OOF; não há política de crédito fornecida e o teste permanece reservado.')
        d.start('Comparação pareada e dependência de atrasos')
        d.image(base64.b64encode(paths['pareada'].read_bytes()).decode('ascii'))
        delta=paired['C_completo_menos_sem_atraso']; bc=paired['C_menos_B']
        d.paragraph('Mesmo conjunto de validação',f"O modelo A aplicado em B obteve ROC-AUC {paired['A_aplicado_B']['metricas']['roc_auc']:.4f}; B, {paired['B']['metricas']['roc_auc']:.4f}; C completo, {paired['C']['metricas']['roc_auc']:.4f}; C sem atrasos, {paired['C_sem_atraso']['metricas']['roc_auc']:.4f}. A foi treinado com uma população maior.")
        d.paragraph('Incerteza',f"Diferença pareada C menos B: {bc['diferenca_auc']:.4f}, IC bootstrap 95% [{bc['ic95_percentil'][0]:.4f}, {bc['ic95_percentil'][1]:.4f}]. Completo menos sem atrasos: {delta['diferenca_auc']:.4f}, IC [{delta['ic95_percentil'][0]:.4f}, {delta['ic95_percentil'][1]:.4f}]. São resultados retrospectivos de amostra pequena, não evidência causal ou prospectiva.")
        if 'C_sem_atraso_menos_B' in paired:
            ab=paired['C_sem_atraso_menos_B']
            d.paragraph('C sem atrasos versus B',f"Diferença pareada de ROC-AUC: {ab['diferenca_auc']:.4f}; IC bootstrap 95% [{ab['ic95_percentil'][0]:.4f}, {ab['ic95_percentil'][1]:.4f}]. O intervalo inclui zero; a amostra não estabelece uma vantagem conclusiva. Outros atributos ainda podem conter informação posterior à decisão.")
        d.start('Limiar de decisão — escolha no treino')
        for scenario in 'ABC':
            folder=ROOT/'reports/experiments/catboost/thresholds'/scenario/f'{scenario}_CB01_baseline_native'
            files=sorted(folder.glob('run_*/thresholds.json'))
            if not files: continue
            threshold=json.loads(files[-1].read_text(encoding='utf-8'))
            for criterion in ('f1','f2'):
                t=threshold['thresholds_treino_oof'][criterion]; v=threshold['validacao'][criterion]
                d.paragraph(f'{scenario} — máximo {criterion.upper()} no treino OOF',f"Limiar {t:.2f}; na validação: precisão {v['precision']:.4f}, recall {v['recall']:.4f}, F1 {v['f1']:.4f} e acurácia {v['accuracy']:.4f}. O limiar é congelado antes de consultar a validação.")
            figure=files[-1].parent/'thresholds.png'
            if figure.exists(): d.image(base64.b64encode(figure.read_bytes()).decode('ascii'))
        d.paragraph('Limites da análise','A seleção usa previsões fora do fold dos baselines fixos, podendo não ser totalmente aninhada em relação à seleção do modelo. Metas de precisão ou recall podem ser inviáveis na grade estudada. Sem custos e política de crédito, não há limiar operacional definido.')
        d.start('Pesos de classe com metas de decisão comparáveis')
        for scenario in ('A','C'):
            for suffix in ('CB01_baseline_native','CB05_balanced'):
                model_id=f'{scenario}_{suffix}'
                files=sorted((ROOT/'reports/experiments/catboost/thresholds'/scenario/model_id).glob('run_*/thresholds.json'))
                if not files: continue
                result=json.loads(files[-1].read_text(encoding='utf-8'))
                for criterion, label in [('recall_0.7','recall de 70%'),('precision_0.5','precisão de 50%')]:
                    t=result['thresholds_treino_oof'][criterion]
                    if t is None:
                        d.paragraph(model_id+' — '+label,'Meta não atingida na grade de treino OOF.')
                        continue
                    v=result['validacao'][criterion]
                    d.paragraph(model_id+' — '+label,f"Meta aplicada no treino OOF; limiar {t:.2f}; validação: precisão {v['precision']:.4f}, recall {v['recall']:.4f}, F1 {v['f1']:.4f}. A meta pode não se manter na validação.")
        shap=ROOT/'reports/figures/catboost/A/shap_agregado.png'
        if shap.exists():
            d.start('Importância e SHAP — baseline A'); d.image(base64.b64encode(shap.read_bytes()).decode('ascii'))
            d.paragraph('Interpretação','Idade do CNPJ, natureza jurídica e segmento aparecem entre os atributos de maior importância nativa. A figura SHAP usa apenas 30 clientes do treino e mostra média absoluta em raw score/log-odds; não são pontos percentuais de probabilidade. Importância pode ser compartilhada por variáveis correlacionadas e não implica causalidade.')
        d.start('Decisões, limitações e próximos passos')
        d.paragraph('O que foi concluído',f'{len(r)} modelos constam neste relatório, com resultados por cenário. Também foram calculadas comparações pareadas com bootstrap, importância agregada de A e limiares OOF para os baselines.')
        from .catboost_queue import plan, load_state
        planned=plan(); completed=set(r.experiment_id); pending=[item for item in planned if item['id'] not in completed]
        state=load_state() or {}; running=[item['id'] for item in state.get('items',[]) if item.get('status')=='em_execucao']
        d.paragraph('Estado da fila',f"O plano atual contém {len(planned)} configurações individuais; {len(pending)} ainda não têm resultado concluído no registro, incluindo eventuais execuções em andamento. Em andamento no último checkpoint: {', '.join(running) if running else 'nenhuma'}. Busca aleatória e calibração são adicionais à fila individual.")
        d.paragraph('O que permanece pendente','As configurações ausentes do registro continuam pendentes, incluindo outras combinações de pesos, reamostragem, categorias, complexidade e ablações; busca ampla, calibração, seleção supervisionada, importância por permutação e explicações adicionais. O estudo ainda não tem campeão CatBoost; não há comparação final entre algoritmos.')
        d.paragraph('Custo e reprodutibilidade','Os baselines de cinco folds levaram aproximadamente 195 a 316 segundos cada em CPU, incluindo ajuste final. A execução integral de dezenas de configurações e buscas extensas pode levar horas. O relatório Markdown e o README documentam os comandos e as pendências; os modelos e previsões locais não devem ser publicados.')
        d.paragraph('Referências','Documentação oficial de categorias: https://catboost.ai/docs/en/features/categorical-features. Detecção de sobreajuste: https://catboost.ai/docs/en/references/training-parameters/overfitting-detection. Fontes dos resultados: registro central, métricas persistidas e comparação pareada local.')
        d.close()


def main():
    r,paired=dados(); paths=gerar_figuras(r,paired); inserir_notebook(r,paired,paths); pdf_detalhado(r,paired,paths)
    print('Notebook detalhado e PDF atualizados a partir de resultados persistidos:',PDF)


if __name__=='__main__': main()
