"""Guia pedagógico e quadros rastreáveis a partir dos resultados já persistidos.

Não ajusta modelos e não lê o conjunto de teste. Preserve células pré-existentes.
"""
import base64
import argparse
import json
import shutil
from pathlib import Path
import fitz
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from src.data_loader import ROOT
from src.gerar_relatorio_integrado import Document
from .evaluation import evaluate
from .experiment_tracker import registry
from .catboost_thresholds import escolher_limiares
from .random_forest_report import info
from .random_forest_experiments import plan

FIG=ROOT/'reports/figures/random_forest/guia'
SEARCH=ROOT/'reports/quadro_busca_random_forest.csv'
ALL=ROOT/'reports/quadro_random_forest_por_estudo.csv'
MARK='praso_rf_guia_2026'


def dataframe():
    d=registry(); d=d[(d.algorithm=='RandomForestClassifier')&(d.status=='concluido')].sort_values('created_utc').drop_duplicates('experiment_id',keep='last').copy()
    def stage(id):
        key=id.split('_',1)[1]
        for token,label in [('RF01_','01 Baselines'),('RF02_','02 Categorias raras'),('RF03_','02 Frequência'),('RF04_','02 Target encoding'),('RF06_','06 Pesos'),('RF07_','03 Quantidade de árvores'),('RF08_','04 Profundidade'),('RF09_','04 Folhas'),('RF10_','04 Divisão mínima'),('RF11_','05 Atributos por divisão'),('RF12_','05 Bootstrap e amostras'),('RF13_','05 Critério de divisão'),('RF14_','06 Reamostragem'),('RF15_','07 Ablações'),('RF16_','06 Balanced Random Forest'),('RF17_','08 Seleção de atributos'),('RF20_','09 Busca aleatória')]:
            if key.startswith(token): return label
        return 'Outros'
    d['estudo']=d.experiment_id.map(stage); return d


def expanded(d):
    out=[]
    for _,r in d.iterrows():
        meta,m=info(r); cfg=meta['signature']['config']; params=cfg.get('rf_params',{}); cv=pd.read_csv(Path(r.model_path).parent/'cv_results.csv').sort_values('fold')
        row={'cenario':r.scenario,'estudo':r.estudo,'modelo':r.experiment_id,'representacao':cfg.get('representation','onehot'),'arvores':params.get('n_estimators',300),'criterio':params.get('criterion','gini'),'profundidade':str(params.get('max_depth',None)),'min_folha':params.get('min_samples_leaf',1),'min_divisao':params.get('min_samples_split',2),'max_features':str(params.get('max_features','sqrt')),'bootstrap':params.get('bootstrap',True),'max_samples':str(params.get('max_samples',None)),'pesos':str(params.get('class_weight',None)),'configuracao':json.dumps(cfg,ensure_ascii=False,sort_keys=True),'roc_auc_cv':r.cv_roc_auc_mean,'desvio_cv':r.cv_roc_auc_std,'ap_cv':r.cv_average_precision_mean,'brier_oof':m['oof_treino']['brier_score'],'logloss_oof':m['oof_treino']['log_loss'],'roc_auc_validacao':r.validation_roc_auc,'ap_validacao':r.validation_average_precision,'acuracia_validacao':r.validation_accuracy,'precisao_validacao':r.validation_precision,'recall_validacao':r.validation_recall,'f1_validacao':r.validation_f1,'brier_validacao':r.validation_brier_score,'tempo_total_s':m['tempo_total_segundos'],'dimensao':meta['n_atributos'],'modelo_relativo':Path(r.model_path).relative_to(ROOT).as_posix()}
        row.update({f'fold_{int(f.fold)}':f.roc_auc for _,f in cv.iterrows()}); out.append(row)
    return pd.DataFrame(out)


def historico(sub):
    shortlist=sub[sub.validation_roc_auc>=sub.validation_roc_auc.max()-.02]
    shortlist=shortlist[shortlist.cv_roc_auc_mean>=shortlist.cv_roc_auc_mean.max()-.01]
    return shortlist.sort_values(['validation_roc_auc','cv_roc_auc_std'],ascending=[False,True]).iloc[0]


def choose(d):
    result={}
    for s in 'AC':
        sub=d[d.scenario==s]; auc=sub.sort_values(['cv_roc_auc_mean','cv_roc_auc_std'],ascending=[False,True]).iloc[0]
        with_brier=[(info(r)[1]['oof_treino']['brier_score'],r) for _,r in sub.iterrows()]
        score,prob=min(with_brier,key=lambda z:z[0]); simple=sub[sub.experiment_id.eq('A_RF09_leaf_5' if s=='A' else 'C_RF08_depth_5')].iloc[0]
        candidates=[('Discriminação — maior ROC-AUC CV',auc),('Probabilidade — menor Brier OOF',prob),('Alternativa simples — regularização isolada',simple),('Heurística histórica — exploratória',historico(sub))]
        result[s]=[]
        for role,r in candidates:
            path=Path(r.model_path).parent; oo=pd.read_csv(path/'treino_probabilidades_oof.csv'); val=pd.read_csv(path/'validacao_probabilidades.csv')
            grid=pd.DataFrame([evaluate(oo.alvo,oo.probabilidade_oof,float(t)) for t in np.linspace(.05,.95,91)])
            t=escolher_limiares(grid)['f1']; v=evaluate(val.alvo,val.probabilidade,t); m=info(r)[1]
            result[s].append({'papel':role,'id':r.experiment_id,'cv':r.cv_roc_auc_mean,'std':r.cv_roc_auc_std,'ap_cv':r.cv_average_precision_mean,'brier_oof':m['oof_treino']['brier_score'],'logloss_oof':m['oof_treino']['log_loss'],'val_auc':r.validation_roc_auc,'val_ap':r.validation_average_precision,'accuracy':r.validation_accuracy,'precision05':r.validation_precision,'recall05':r.validation_recall,'brier_val':r.validation_brier_score,'limiar_f1_oof':t,'precisao_limiar':v['precision'],'recall_limiar':v['recall'],'fp':v['fp'],'fn':v['fn']})
    return result


def save(fig,name):
    FIG.mkdir(parents=True,exist_ok=True); fig.tight_layout(); path=FIG/name; fig.savefig(path,dpi=150,bbox_inches='tight'); plt.close(fig); return path


def figures(d,exp,candidates):
    paths={}; FIG.mkdir(parents=True,exist_ok=True)
    for s in 'ABC':
        search=exp[(exp.cenario==s)&(exp.estudo=='09 Busca aleatória')].sort_values('roc_auc_cv')
        if not search.empty:
            y=np.arange(len(search)); fig,ax=plt.subplots(figsize=(10,max(4,len(search)*.34)))
            ax.errorbar(search.roc_auc_cv,y,xerr=search.desvio_cv,fmt='o',capsize=2,color='#315d88',label='CV: média ± desvio entre folds')
            ax.scatter(search.roc_auc_validacao,y,marker='x',color='#b45151',label='Validação externa')
            ax.set_yticks(y,search.modelo.str.replace(s+'_RF20_tuning_','',regex=False));ax.set_xlabel('ROC-AUC');ax.set_ylabel('Número da tentativa');ax.set_title(f'Busca aleatória — cenário {s}');ax.legend(loc='lower right'); paths['busca_'+s]=save(fig,'busca_'+s+'.png')
    for s in 'AC':
        ids=[f'{s}_RF01_baseline',f'{s}_RF13_entropy',f'{s}_RF13_log_loss']; sub=d.set_index('experiment_id').loc[ids]
        x=np.arange(3); fig,ax=plt.subplots(figsize=(8,4.2)); ax.bar(x-.18,sub.cv_roc_auc_mean,.36,label='CV: média ROC-AUC'); ax.bar(x+.18,sub.validation_roc_auc,.36,label='Validação: ROC-AUC'); ax.errorbar(x-.18,sub.cv_roc_auc_mean,yerr=sub.cv_roc_auc_std,fmt='none',ecolor='black',capsize=3)
        ax.set_xticks(x,['Gini (baseline)','Entropia','Log loss']); ax.set_ylim(0,1); ax.set_ylabel('ROC-AUC');ax.set_title(f'Critério de divisão: cenário {s}');ax.legend();paths['criterio_'+s]=save(fig,'criterio_'+s+'.png')
        choices=candidates[s]; positions=np.arange(len(choices)); fig,ax=plt.subplots(figsize=(10,4.4)); ax.barh(positions-.18,[c['cv'] for c in choices],.35,label='ROC-AUC CV'); ax.barh(positions+.18,[c['val_auc'] for c in choices],.35,label='ROC-AUC validação'); ax.set_yticks(positions,[c['id']+'  ('+c['papel'].split(' — ')[0]+')' for c in choices]);ax.invert_yaxis();ax.set_xlim(0,1);ax.set_xlabel('ROC-AUC');ax.set_title(f'Candidatos por finalidade — cenário {s}');ax.legend();paths['candidatos_'+s]=save(fig,'candidatos_'+s+'.png')
        modelid=f'{s}_RF01_baseline'; source=ROOT/'reports/experiments/random_forest/shap'/modelid/'importancia_agregada.csv'
        if source.exists():
            r=d[d.experiment_id==modelid].iloc[-1]; model=joblib.load(r.model_path); names=sorted(model.columns_,key=len,reverse=True)
            def origin(name):
                x=name.split('__',1)[-1];return next((n for n in names if x==n or x.startswith(n+'_')),x)
            sh=pd.read_csv(source); sh['origem']=sh.atributo_codificado.map(origin)
            sums=sh.groupby('origem',as_index=False).shap_absoluto_medio.sum().sort_values('shap_absoluto_medio').tail(10)
            fig,ax=plt.subplots(figsize=(9,5)); ax.barh(sums.origem,sums.shap_absoluto_medio,color='#427c86');ax.set(xlabel='Soma das médias |SHAP| das colunas codificadas',title=f'SHAP agregado por atributo — {modelid}');paths['shap_'+s]=save(fig,'shap_'+s+'.png')
    return paths


def main(refresh_generated=False):
    d=dataframe(); exp=expanded(d); exp.to_csv(ALL,index=False,encoding='utf8'); search=exp[exp.estudo=='09 Busca aleatória'].sort_values(['cenario','roc_auc_cv'],ascending=[True,False]);search.to_csv(SEARCH,index=False,encoding='utf8')
    picks=choose(d); paths=figures(d,exp,picks)
    notebook=ROOT/'notebooks/07_random_forest.ipynb'; nb=json.loads(notebook.read_text(encoding='utf8'))
    exists=any(c.get('metadata',{}).get(MARK) for c in nb['cells'])
    if exists and not refresh_generated: raise RuntimeError('O guia já existe no notebook; use --refresh-generated apenas se não houver edições manuais nessas células.')
    cells=[]; paragraphs=[]
    def md(t):
        cells.append({'cell_type':'markdown','metadata':{MARK:True},'source':t.strip().splitlines(keepends=True)});paragraphs.append(('text',t))
    def code(src,out): cells.append({'cell_type':'code','metadata':{MARK:True},'source':src.splitlines(keepends=True),'execution_count':None,'outputs':[{'output_type':'stream','name':'stdout','text':out+'\n'}]})
    def img(k):
        if k not in paths:return
        p=paths[k];rel=p.relative_to(ROOT).as_posix();cells.append({'cell_type':'code','metadata':{MARK:True},'source':[f'from IPython.display import display, Image\ndisplay(Image(filename=str(root / "{rel}")))'],'execution_count':None,'outputs':[{'output_type':'display_data','metadata':{},'data':{'image/png':base64.b64encode(p.read_bytes()).decode(),'text/plain':'<Gráfico agregado>'}}]});paragraphs.append(('image',p))
    md('''## Guia de leitura: do experimento à escolha

Este guia organiza as rodadas e os candidatos antes das análises detalhadas que já estavam no notebook. A e C respondem perguntas diferentes; B é controle. **Não misture A e C num único ranking.** C depende de pedidos e é retrospectivo: não sabemos se todos os atributos estavam disponíveis antes do score.

**Caminho da análise:** (1) fixar população, partições e cinco folds; (2) treinar referência One-Hot; (3) alterar uma família de parâmetros por vez; (4) testar combinações na busca aleatória; (5) comparar discriminação, qualidade probabilística e simplicidade; (6) analisar limiares e explicações. A validação externa foi consultada repetidamente no estudo, portanto os números são exploratórios; o teste permanece reservado.''')
    groups=exp.groupby(['cenario','estudo']).size().unstack(fill_value=0).T
    pending_count=sum(item['id'] not in set(d.experiment_id) for item in plan())
    md(f'### Estado atual da fila\n\nHá {len(d)} configurações concluídas e {pending_count} planejadas sem resultado concluído. A contagem de pendências em textos gerados em uma execução anterior pode ser diferente; use este mapa e o checkpoint para consultar a situação atual.')
    md('### Mapa dos estudos realizados\n\nA tabela conta configurações já concluídas por cenário, não clientes nem previsões. Os detalhes completos, inclusive parâmetros, estão no quadro CSV e nas seções individuais abaixo.')
    code("from pathlib import Path\nimport pandas as pd\nroot = Path.cwd()\nif not (root / 'reports').exists(): root = root.parent\nestudos = pd.read_csv(root / 'reports/quadro_random_forest_por_estudo.csv')\nprint(pd.crosstab(estudos.estudo, estudos.cenario).to_string())",groups.to_string())
    md('''### Como a busca foi feita — e por que não é Grid Search

Não houve um Grid Search exaustivo. Foram sorteadas previamente **25 combinações em A, 25 em C e 8 em B**, com sementes fixas, sem usar a validação externa para alterar o espaço. Cada combinação passou pelos mesmos cinco folds de treino, com transformações ajustadas em cada fold; depois, o modelo foi ajustado em todo o treino e avaliado na validação. As configurações e métricas de todas as tentativas foram salvas.

O espaço combinou número de árvores (200, 300, 500), profundidade (5, 8, 12 ou sem limite), mínimo por folha (1, 2, 5, 10), mínimo para dividir (2, 5, 10), atributos por divisão (`sqrt`, `log2`, 0,3, 0,5), critério (Gini ou entropia), representação categórica, pesos e bootstrap. `max_samples` só foi sorteado quando bootstrap estava ligado. Isso é **busca aleatória**, e não demonstra que todos os valores ou combinações possíveis foram testados.

A tabela seguinte mostra cada tentativa e seus cinco resultados por fold; o arquivo também traz todos os hiperparâmetros, AP, Brier OOF, validação e custo. Ordenação por CV é descritiva e escolher o máximo dentre muitas tentativas pode gerar otimismo. O ponto vermelho no gráfico é apenas uma leitura da validação, não a regra para ampliar a busca.''')
    for s in 'ABC':
        table=search[search.cenario==s]; display=table[['modelo','representacao','arvores','criterio','profundidade','min_folha','min_divisao','max_features','bootstrap','max_samples','pesos','roc_auc_cv','desvio_cv','fold_1','fold_2','fold_3','fold_4','fold_5','roc_auc_validacao']].round(4)
        md(f'### Busca aleatória — cenário {s}: {len(table)} tentativas\n\nA numeração do gráfico corresponde ao sufixo do identificador. As barras horizontais representam desvio entre folds, não intervalo de confiança.')
        code(f"busca = pd.read_csv(root / 'reports/quadro_busca_random_forest.csv')\ncolunas = {display.columns.tolist()!r}\nprint(busca[busca.cenario == '{s}'][colunas].round(4).to_string(index=False))",display.to_string(index=False));img('busca_'+s)
    md('''### Impureza, Gini, entropia e log loss

Uma árvore escolhe divisões que tornam os grupos de treino mais homogêneos. Para duas classes, Gini é `1 − (p² + (1−p)²)`; a entropia mede a incerteza com logaritmos. Na classificação binária, quanto mais misturado o grupo, maior a impureza. A árvore compara a redução ponderada de impureza entre divisões candidatas: isso é o **critério de divisão**, não a métrica de avaliação ROC-AUC, nem a importância SHAP. A importância por impureza soma as reduções atribuídas a um campo ao longo da floresta; pode favorecer variáveis com muitas opções de divisão e não prova efeito causal.

O teste abaixo altera apenas `criterion`: baseline Gini versus `entropy` e `log_loss`, com One-Hot, 300 árvores, semente 42 e os mesmos folds. No scikit-learn usado aqui, entropia e log loss usam o mesmo critério de informação; as previsões salvas foram verificadas e coincidem dentro da precisão numérica. Isso é um achado desta implementação, não prova de equivalência de todos os algoritmos. Variações dentro da busca conjunta mudam vários parâmetros ao mesmo tempo e não isolam o efeito do critério.''')
    for s in 'AC':
        sub=d.set_index('experiment_id').loc[[f'{s}_RF01_baseline',f'{s}_RF13_entropy',f'{s}_RF13_log_loss']]
        table=exp.set_index('modelo').loc[sub.index,['roc_auc_cv','desvio_cv','roc_auc_validacao','ap_validacao','brier_validacao']].round(4)
        md(f'### Critério de divisão — cenário {s}\n\nCompare CV e validação separadamente; o Brier é melhor quanto menor. Diferenças pequenas entre cinco folds não estabelecem superioridade estatística.')
        code(f"ids = {sub.index.tolist()!r}\nprint(estudos.set_index('modelo').loc[ids, ['roc_auc_cv','desvio_cv','roc_auc_validacao','ap_validacao','brier_validacao']].round(4).to_string())",table.to_string());img('criterio_'+s)
    md('''### O que mostram os gráficos SHAP?

Cada ponto do beeswarm é uma observação da amostra de treino, sem identificação. O eixo horizontal é a contribuição do atributo para a probabilidade estimada de inadimplência **em relação à referência**: à direita aumenta a previsão desse cliente; à esquerda diminui. Zero significa contribuição nula naquele modelo e naquela referência. As cores representam valores baixos/altos da coluna codificada, não a classe verdadeira. Em variáveis One-Hot, 0 e 1 representam ausência ou presença da categoria; numa faixa categórica, não interprete cor ou distância como idade ou valor numérico real.

A dispersão horizontal mostra como as contribuições variam entre clientes da amostra, não uma nuvem da população inteira nem relação causal. Nos gráficos de dependência, cada ponto cruza o valor de uma coluna codificada com seu SHAP; uma tendência não prova causa. Os dados de referência vieram de 20 clientes do treino; o método interventional pode formar combinações irreais entre atributos correlacionados.

Para simplificar a leitura, os gráficos abaixo somam, por atributo original, as médias dos valores absolutos das suas colunas codificadas. Uma barra maior indica maior magnitude média no modelo e na amostra: **não informa direção nem causalidade**. A soma de magnitudes não considera cancelamentos entre colunas e não deve ser confundida com o SHAP líquido do grupo. A amostra inicial teve 50 clientes; no baseline C, cinco foram excluídos por falha na verificação de aditividade, restando 45. Os gráficos detalhados originais permanecem nas seções de cada cenário.''')
    for s in 'AC':
        md(f'### SHAP agregado para a referência do cenário {s}\n\nLeia primeiro as barras para identificar os grupos mais influentes e depois os beeswarms originais para verificar se as contribuições individuais aparecem à esquerda ou à direita de zero.')
        img('shap_'+s)
    md('''## Como escolher os modelos mais bem apresentados

Não existe um único melhor para todas as perguntas. Compare primeiro os resultados **internos** e a dispersão dos folds; use a validação para verificar o comportamento da amostra, sem transformá-la numa nova busca. Para cada cenário, apresentamos: maior ROC-AUC média em CV; menor Brier nas previsões OOF; uma alternativa simples com apenas um parâmetro alterado; e a heurística histórica da regressão logística, apenas para comparabilidade.

A heurística histórica filtra modelos até 0,02 da maior ROC-AUC de validação, depois retém os que estão até 0,01 da melhor CV nesse grupo e escolhe a maior ROC-AUC de validação. Ela **usa a validação na seleção**, portanto o resultado pode ser otimista e não é avaliação final. Não é a regra recomendada para escolher exclusivamente com base nos folds. A diferença entre regras mostra por que precisamos registrar a finalidade antes de eleger um candidato.''')
    for s in 'AC':
        entries=picks[s]; frame=pd.DataFrame(entries); view=frame[['papel','id','cv','std','ap_cv','brier_oof','val_auc','val_ap','accuracy','precision05','recall05','brier_val']].round(4)
        md(f'### Cenário {s} — candidatos por finalidade\n\nAcurácia, precisão e recall usam o limiar 0,5; Brier menor é melhor. Uma mesma configuração pode aparecer em mais de um papel. Uma diferença de ROC-AUC não determina sozinha a qualidade das probabilidades ou a capacidade de detectar inadimplentes.')
        md('#### Números dos candidatos\n\n'+'\n'.join(f"**{x['papel']} — {x['id']}:** ROC-AUC CV {x['cv']:.4f} ± {x['std']:.4f}; Brier OOF {x['brier_oof']:.4f}; validação: ROC-AUC {x['val_auc']:.4f}, AP {x['val_ap']:.4f}, acurácia {x['accuracy']:.4f}, precisão {x['precision05']:.4f}, recall {x['recall05']:.4f} e Brier {x['brier_val']:.4f}." for x in entries))
        code(f"candidatos = pd.read_csv(root / 'reports/candidatos_random_forest_provisorios.csv')\ncolunas = {view.columns.tolist()!r}\nprint(candidatos[candidatos.cenario == '{s}'][colunas].round(4).to_string(index=False))",view.to_string(index=False));img('candidatos_'+s)
        auc=entries[0];prob=entries[1];simple=entries[2];hist=entries[3]
        md(f"**Leitura e encaminhamento:** para discriminação, preserve `{auc['id']}` (CV {auc['cv']:.4f} ± {auc['std']:.4f}); para probabilidade, preserve `{prob['id']}` (Brier OOF {prob['brier_oof']:.4f}); `{simple['id']}` é uma alternativa de regularização simples, e `{hist['id']}` reproduz a regra histórica que utiliza validação. Compare-os na etapa posterior com candidatos dos outros algoritmos nos mesmos clientes. "+('Em C, o uso retrospectivo dos pedidos e o risco de vazamento temporal precisam ser resolvidos antes de qualquer aplicação prospectiva.' if s=='C' else 'Para novos clientes, confirme a disponibilidade dos atributos no momento da decisão.'))
        md(f"**Limiar experimental:** no candidato de discriminação, maximizar F1 nas previsões OOF do treino escolheu {auc['limiar_f1_oof']:.2f}. Aplicado à validação, isso resultou em precisão {auc['precisao_limiar']:.4f}, recall {auc['recall_limiar']:.4f}, {auc['fp']} falsos positivos e {auc['fn']} falsos negativos. Esses valores não são uma política de crédito; a seleção do modelo e do limiar não foi aninhada e os custos dos erros não foram informados.")
    md('''### O que ainda impede uma escolha definitiva

O estudo é parcial: há configurações pendentes, seleção e calibração sem avaliação aninhada completa, explicações SHAP baseadas em amostras pequenas e incerteza temporal dos dados comportamentais. Os modelos calibrados foram avaliados à parte e não entram automaticamente no ranking acima: só há métricas de validação, não Brier OOF aninhado comparável. Na próxima etapa, congele candidatos, critérios e limiares, compare os algoritmos nos mesmos registros e só então avalie o teste reservado.''')
    pd.concat([pd.DataFrame([{'cenario':s,**x} for x in picks[s]]) for s in 'AC'],ignore_index=True).to_csv(ROOT/'reports/candidatos_random_forest_provisorios.csv',index=False,encoding='utf8')
    if exists: nb['cells']=[c for c in nb['cells'] if not c.get('metadata',{}).get(MARK)]
    nb['cells'][1:1]=cells;notebook.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
    guide=ROOT/'reports/guia_decisao_random_forest.pdf'
    with PdfPages(guide,metadata={'Title':'Random Forest — guia de leitura e decisão','Author':'Projeto Praso'}) as pdf:
        doc=Document(pdf); doc.start('Random Forest — guia de leitura e decisão','Resultados salvos, cinco folds e validação; estudo parcial')
        for typ,content in paragraphs:
            if typ=='image':
                if content.name in ('busca_A.png','busca_C.png'):
                    from PIL import Image
                    doc.ensure(.62); ax=doc.fig.add_axes([.08,doc.y-.58,.84,.56]);ax.imshow(Image.open(content));ax.axis('off');doc.y-=.59
                else: doc.image(base64.b64encode(content.read_bytes()).decode('ascii'))
                continue
            text=content.replace('**','').strip(); lines=text.splitlines(); title=lines[0].lstrip('# ').strip(); body=' '.join(x.strip() for x in lines[1:] if x.strip())
            if title and body: doc.paragraph(title,body)
            else: doc.paragraph('Leitura',text)
        doc.start('Tabela completa das tentativas')
        for s in 'ABC':
            doc.paragraph('Cenário '+s,'O quadro completo inclui configurações e métricas de todos os folds. Veja também reports/quadro_busca_random_forest.csv.')
            for _,r in search[search.cenario==s].iterrows():
                doc.paragraph(r.modelo,f"{r.representacao}; árvores {r.arvores}; critério {r.criterio}; profundidade {r.profundidade}; folha {r.min_folha}; divisão {r.min_divisao}; atributos {r.max_features}; bootstrap {r.bootstrap}; max_samples {r.max_samples}; pesos {r.pesos}. ROC-AUC CV {r.roc_auc_cv:.4f} ± {r.desvio_cv:.4f}; validação {r.roc_auc_validacao:.4f}; Brier OOF {r.brier_oof:.4f}.")
        doc.close()
    combined=ROOT/'reports/relatorio_random_forest_com_guia.pdf'
    with fitz.open() as document, fitz.open(guide) as first, fitz.open(ROOT/'reports/relatorio_random_forest.pdf') as detail:
        document.insert_pdf(first);document.insert_pdf(detail);document.set_metadata({'title':'Random Forest — guia e experimentos detalhados','author':'Projeto Praso'});document.save(combined,garbage=4,deflate=True)
    print('Guia e relatório integrado criados:',guide,combined,'células novas:',len(cells),'tentativas:',len(search))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--refresh-generated',action='store_true');main(parser.parse_args().refresh_generated)
