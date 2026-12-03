"""Documentação agregada; não treina e não consulta o teste."""
import base64
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.metrics import roc_auc_score,roc_curve,precision_recall_curve
from sklearn.calibration import calibration_curve
from src.data_loader import ROOT
from src.gerar_relatorio_integrado import Document
from .data_preparation import load_scenarios
from .evaluation import evaluate
from .experiment_tracker import registry
from .random_forest_experiments import plan,previous
from .catboost_thresholds import escolher_limiares

FIG=ROOT/'reports/figures/random_forest'


def rows():
    df=registry(); return df[(df.algorithm=='RandomForestClassifier')&(df.status=='concluido')].sort_values('created_utc').drop_duplicates('experiment_id',keep='last')


def threshold_data(row):
    path=Path(row.model_path).parent
    train=pd.read_csv(path/'treino_probabilidades_oof.csv'); val=pd.read_csv(path/'validacao_probabilidades.csv')
    grid=pd.DataFrame([evaluate(train.alvo,train.probabilidade_oof,float(t)) for t in np.linspace(.05,.95,91)])
    choices=escolher_limiares(grid); choices['padrao_05']=.5
    result={'thresholds_treino_oof':choices,'validacao':{k:evaluate(val.alvo,val.probabilidade,t) for k,t in choices.items() if t is not None},'aviso':'Metas escolhidas no treino OOF; não são política de crédito. Seleção de modelo não é necessariamente aninhada.'}
    dest=ROOT/'reports/experiments/random_forest/thresholds'/row.experiment_id; dest.mkdir(parents=True,exist_ok=True)
    (dest/'thresholds.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    return grid,result


def paired(df):
    ids=['B_RF01_baseline','C_RF01_baseline','C_RF15_sem_atraso']
    if not set(ids).issubset(set(df.experiment_id)): return None
    frames={}
    for id in ids:
        row=df[df.experiment_id==id].iloc[-1]
        frames[id]=pd.read_csv(Path(row.model_path).parent/'validacao_probabilidades.csv').sort_values('id_cliente').reset_index(drop=True)
    baseline=frames[ids[0]]
    if any(not baseline[['id_cliente','alvo']].equals(f[['id_cliente','alvo']]) for f in frames.values()): raise ValueError('B e C não estão pareados')
    rng=np.random.RandomState(42); ys=baseline.alvo.to_numpy(); strata=[np.flatnonzero(ys==i) for i in (0,1)]; out={}
    for left,right in [('C_RF01_baseline','B_RF01_baseline'),('C_RF15_sem_atraso','B_RF01_baseline'),('C_RF01_baseline','C_RF15_sem_atraso')]:
        p=frames[left].probabilidade.to_numpy(); q=frames[right].probabilidade.to_numpy()
        delta=roc_auc_score(ys,p)-roc_auc_score(ys,q); samples=[]
        for _ in range(1000):
            ix=np.concatenate([rng.choice(x,len(x),replace=True) for x in strata]); samples.append(roc_auc_score(ys[ix],p[ix])-roc_auc_score(ys[ix],q[ix]))
        out[left+' menos '+right]={'diferenca_auc':delta,'ic95_percentil':np.percentile(samples,[2.5,97.5]).tolist()}
    data,_=load_scenarios(); overlap=set(data['A']['treino']['ids']) & set(data['B']['validacao']['ids'])
    out['sobreposicao_treino_A_validacao_B']=len(overlap)
    if not overlap:
        import joblib
        a=df[df.experiment_id=='A_RF01_baseline']
        if not a.empty:
            p=joblib.load(a.iloc[-1].model_path).predict_proba(data['B']['validacao']['X'])[:,1]
            out['A_aplicado_B_auc']=float(roc_auc_score(data['B']['validacao']['y'],p))
    dest=ROOT/'reports/experiments/random_forest'; dest.mkdir(parents=True,exist_ok=True); (dest/'comparacao_pareada.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
    return out


def visuals(df):
    FIG.mkdir(parents=True,exist_ok=True); paths={}
    for scenario in 'ABC':
        sub=df[df.scenario==scenario]
        if sub.empty: continue
        essential=[f'{scenario}_RF01_baseline',f'{scenario}_RF15_sem_atraso']; selected=sub.sort_values('cv_roc_auc_mean',ascending=False).head(7)
        selected=pd.concat([selected,sub[sub.experiment_id.isin(essential)]]).drop_duplicates('experiment_id')
        y=np.arange(len(selected)); fig,ax=plt.subplots(figsize=(10,max(3.7,.65*len(selected))))
        ax.barh(y-.17,selected.validation_roc_auc,height=.32,label='ROC-AUC validação'); ax.barh(y+.17,selected.validation_average_precision,height=.32,label='Average Precision validação')
        ax.errorbar(selected.cv_roc_auc_mean,y-.17,xerr=selected.cv_roc_auc_std,fmt='o',color='black',capsize=3,label='ROC-AUC CV ± desvio')
        ax.set(yticks=y,yticklabels=selected.experiment_id,xlim=(0,1),xlabel='Métrica',title=f'Cenário {scenario}: melhores em CV e referências'); ax.invert_yaxis(); ax.legend(loc='lower right'); fig.tight_layout()
        path=FIG/f'comparacao_{scenario}.png'; fig.savefig(path,dpi=140); plt.close(fig); paths['comparacao_'+scenario]=path
        baseline=sub[sub.experiment_id==f'{scenario}_RF01_baseline']
        if baseline.empty: continue
        row=baseline.iloc[-1]; grid,thresholds=threshold_data(row); train=pd.read_csv(Path(row.model_path).parent/'treino_probabilidades_oof.csv'); val=pd.read_csv(Path(row.model_path).parent/'validacao_probabilidades.csv')
        fig,axes=plt.subplots(1,2,figsize=(11,4.5))
        for col in ('precision','recall','f1','f2','specificity'): axes[0].plot(grid.threshold,grid[col],label=col)
        axes[0].set(title='Métricas no treino OOF',xlabel='Limiar',ylabel='Métrica'); axes[0].legend(fontsize=8)
        fpr,tpr,_=roc_curve(val.alvo,val.probabilidade); prec,rec,_=precision_recall_curve(val.alvo,val.probabilidade)
        axes[1].plot(fpr,tpr,label='ROC'); axes[1].plot(rec,prec,label='Precisão × recall'); axes[1].plot([0,1],[0,1],':',color='gray'); axes[1].set(title='Curvas na validação',xlabel='FPR / recall',ylabel='TPR / precisão'); axes[1].legend(); fig.tight_layout()
        path=FIG/f'limiares_{scenario}.png'; fig.savefig(path,dpi=140); plt.close(fig); paths['limiares_'+scenario]=path
        matrix=np.array([[int(row.validation_tn),int(row.validation_fp)],[int(row.validation_fn),int(row.validation_tp)]])
        fig,ax=plt.subplots(figsize=(5,4)); im=ax.imshow(matrix,cmap='Blues');
        for i in (0,1):
            for j in (0,1): ax.text(j,i,str(matrix[i,j]),ha='center',va='center',fontsize=15,color='white' if matrix[i,j]>matrix.max()*.55 else 'black')
        ax.set(xticks=[0,1],xticklabels=['Não inadimplente','Inadimplente'],yticks=[0,1],yticklabels=['Não inadimplente','Inadimplente'],xlabel='Previsto',ylabel='Real',title=f'Validação {scenario}, limiar 0,5'); fig.colorbar(im,ax=ax); fig.tight_layout(); path=FIG/f'confusao_{scenario}.png'; fig.savefig(path,dpi=140); plt.close(fig); paths['confusao_'+scenario]=path
        tree_rows=sub[sub.experiment_id.str.contains('RF07_trees_') | sub.experiment_id.eq(f'{scenario}_RF01_baseline')].copy()
        if len(tree_rows)>1:
            tree_rows['n_arvores']=tree_rows.experiment_id.str.extract(r'trees_(\d+)').fillna('300').astype(int); tree_rows=tree_rows.sort_values('n_arvores')
            fig,ax=plt.subplots(figsize=(8,4)); ax.plot(tree_rows.n_arvores,tree_rows.cv_roc_auc_mean,marker='o',label='ROC-AUC CV'); ax.plot(tree_rows.n_arvores,tree_rows.validation_roc_auc,marker='o',label='ROC-AUC validação'); ax.plot(tree_rows.n_arvores,tree_rows.validation_average_precision,marker='o',label='AP validação'); ax.plot(tree_rows.n_arvores,tree_rows.validation_brier_score,marker='o',label='Brier validação (menor é melhor)'); ax.set(xlabel='Árvores',ylabel='Métrica',title='Quantidade de árvores — '+scenario); ax.legend(); fig.tight_layout(); path=FIG/f'arvores_{scenario}.png'; fig.savefig(path,dpi=140); plt.close(fig); paths['arvores_'+scenario]=path
        interpret=FIG/f'importancia_{scenario}_RF01_baseline.png'
        if interpret.exists(): paths['importancia_'+scenario]=interpret
        for name in ('shap_beeswarm','shap_dependencia'):
            explanation=FIG/f'{name}_{scenario}_RF01_baseline.png'
            if explanation.exists(): paths[name+'_'+scenario]=explanation
        for explanation in FIG.glob(f'shap_beeswarm_{scenario}_*.png'):
            model_id=explanation.stem.removeprefix('shap_beeswarm_')
            if model_id!=f'{scenario}_RF01_baseline':
                paths['shap_candidato_'+model_id]=explanation
                dependence=FIG/f'shap_dependencia_{model_id}.png'
                if dependence.exists(): paths['dependencia_candidato_'+model_id]=dependence
    return paths


def calibration_visuals(df,calibrated,paths):
    for scenario in ('A','C'):
        ident=f'{scenario}_RF01_baseline'; base=df[df.experiment_id==ident]; subset=calibrated[calibrated.experiment_id.str.startswith(ident+'_calibrado_',na=False)]
        if base.empty or subset.empty: continue
        fig,axes=plt.subplots(1,2,figsize=(10,4.3))
        for label,path in [('original',Path(base.iloc[-1].model_path))]+[(row.experiment_id.rsplit('_',1)[-1],Path(row.model_path)) for _,row in subset.iterrows()]:
            pred=pd.read_csv(path.parent/'validacao_probabilidades.csv'); frac,mean=calibration_curve(pred.alvo,pred.probabilidade,n_bins=6,strategy='quantile')
            axes[0].plot(mean,frac,marker='o',label=label); axes[1].hist(pred.probabilidade,bins=12,alpha=.4,label=label)
        axes[0].plot([0,1],[0,1],':',color='gray'); axes[0].set(title='Calibração na validação',xlabel='Probabilidade média',ylabel='Fração observada')
        axes[1].set(title='Distribuição das probabilidades',xlabel='Probabilidade',ylabel='Clientes'); axes[0].legend(); axes[1].legend(); fig.suptitle(ident); fig.tight_layout(); path=FIG/f'calibracao_{scenario}.png'; fig.savefig(path,dpi=140); plt.close(fig); paths['calibracao_'+scenario]=path


def info(row):
    path=Path(row.model_path).parent
    return json.loads((path/'metadata.json').read_text(encoding='utf8')),json.loads((path/'metrics.json').read_text(encoding='utf8'))


def summary_text(row,baseline):
    meta,m=info(row); change=json.dumps(meta['signature']['config'],ensure_ascii=False)
    variant=meta['signature']['config'].get('variant')
    variant_text=(f"Variante BalancedRandomForestClassifier do imbalanced-learn {meta['signature'].get('imblearn','')}: sampling_strategy=all, replacement=True e bootstrap=False; a reamostragem ocorre internamente por árvore. " if variant=='balanced_forest' else '')
    oob=m.get('oob'); oobtext=f"OOB ROC-AUC {oob['roc_auc']:.4f}, AP {oob['average_precision']:.4f}, Brier {oob['brier_score']:.4f}, log loss {oob['log_loss']:.4f} e acurácia padrão {oob['score_padrao']:.4f}; {oob['sem_previsao']} registros sem OOB válido." if oob else 'OOB indisponível ou não calculado para dados reamostrados.'
    return (f"Hipótese: {meta['hipotese']} Referência: {meta['referencia']}. Alteração: {change}. {variant_text}"
        f"CV ROC-AUC {row.cv_roc_auc_mean:.4f} ± {row.cv_roc_auc_std:.4f}; validação ROC-AUC {row.validation_roc_auc:.4f}, AP {row.validation_average_precision:.4f}, acurácia {row.validation_accuracy:.4f}, acurácia balanceada {row.validation_balanced_accuracy:.4f}, precisão {row.validation_precision:.4f}, recall {row.validation_recall:.4f}, especificidade {row.validation_specificity:.4f}, F1 {row.validation_f1:.4f}, F2 {row.validation_f2:.4f}, MCC {row.validation_mcc:.4f}, Brier {row.validation_brier_score:.4f} e log loss {row.validation_log_loss:.4f}. Matriz: TN {int(row.validation_tn)}, FP {int(row.validation_fp)}, FN {int(row.validation_fn)}, TP {int(row.validation_tp)}. "
        f"Diferenças frente ao baseline (em pontos de métrica): ROC-AUC CV {row.cv_roc_auc_mean-baseline.cv_roc_auc_mean:+.4f}; desvio CV {row.cv_roc_auc_std-baseline.cv_roc_auc_std:+.4f}; validação ROC-AUC {row.validation_roc_auc-baseline.validation_roc_auc:+.4f}, AP {row.validation_average_precision-baseline.validation_average_precision:+.4f}, recall {row.validation_recall-baseline.validation_recall:+.4f}, Brier {row.validation_brier_score-baseline.validation_brier_score:+.4f} (menor é melhor). Treino ROC-AUC {m['treino']['roc_auc']:.4f}; diferenças frente à CV sugerem possível ajuste excessivo, sem diagnosticá-lo isoladamente. {oobtext} "
        f"Atributos após codificação: {meta['n_atributos']}; profundidade média {meta['profundidade_media']:.1f}, folhas médias {meta['folhas_media']:.1f}; duração total {m['tempo_total_segundos']:.1f} s; arquivo {meta['tamanho_bytes']/1048576:.2f} MiB. Métricas de classe usam limiar 0,5.")


def generate():
    df=rows()
    if df.empty: raise ValueError('Ainda não há experimentos Random Forest concluídos')
    paths=visuals(df); pair=paired(df); cols=pd.read_csv(ROOT/'reports/quadro_padronizado_regressao_logistica.csv',nrows=0).columns
    all_rows=registry(); calibrated=all_rows[(all_rows.algorithm=='RandomForestCalibrated')&(all_rows.status=='concluido')]
    calibration_visuals(df,calibrated,paths)
    comparisons=[]
    for scenario in 'ABC':
        for algorithm,ident in [('Regressão logística',f'{scenario}_LR01_baseline'),('CatBoost',f'{scenario}_CB01_baseline_native'),('Random Forest',f'{scenario}_RF01_baseline')]:
            found=all_rows[(all_rows.experiment_id==ident)&(all_rows.status=='concluido')]
            if not found.empty:
                r=found.iloc[-1]; comparisons.append({'cenario':scenario,'algoritmo':algorithm,'roc_auc_cv':r.cv_roc_auc_mean,'desvio_cv':r.cv_roc_auc_std,'roc_auc_validacao':r.validation_roc_auc,'ap_validacao':r.validation_average_precision,'brier_validacao':r.validation_brier_score,'log_loss_validacao':r.validation_log_loss})
    df.reindex(columns=cols).to_csv(ROOT/'reports/quadro_padronizado_random_forest.csv',index=False,encoding='utf8')
    planned=plan(); done=set(df.experiment_id); state=previous(); pending=[x for x in planned if x['id'] not in done]
    planned_by_id={x['id']:x for x in planned}; details=[]
    for _,row in df.iterrows():
        meta,metrics=info(row); baseline=df[df.experiment_id==f'{row.scenario}_RF01_baseline'].iloc[-1]; config=meta['signature']['config']; item=planned_by_id[row.experiment_id]
        details.append({'algoritmo':'RandomForestClassifier','cenario':row.scenario,'id':row.experiment_id,'referencia':meta['referencia'],'hipotese':meta['hipotese'],'prioridade':item['prioridade'],'config':json.dumps(config,ensure_ascii=False),'representacao':config.get('representation','onehot'),'balanceamento':str(config.get('sampling',config.get('rf_params',{}).get('class_weight',config.get('variant','nenhum')))),'roc_auc_cv':row.cv_roc_auc_mean,'desvio_cv':row.cv_roc_auc_std,'delta_cv':row.cv_roc_auc_mean-baseline.cv_roc_auc_mean,'roc_auc_validacao':row.validation_roc_auc,'delta_validacao':row.validation_roc_auc-baseline.validation_roc_auc,'brier_validacao':row.validation_brier_score,'tempo_total_segundos':metrics['tempo_total_segundos'],'tempo_inferencia_segundos':metrics['tempo_inferencia_validacao_segundos'],'n_atributos':meta['n_atributos'],'caminho_relativo':Path(row.model_path).relative_to(ROOT).as_posix(),'status':'concluido'})
    pd.DataFrame(details).to_csv(ROOT/'reports/experiments/random_forest/registro_detalhado.csv',index=False,encoding='utf8')
    provisional=[]
    for scenario in ('A','C'):
        sub=df[df.scenario==scenario]
        if sub.empty: continue
        best=sub.loc[sub.cv_roc_auc_mean.idxmax()]
        oo=[(info(row)[1]['oof_treino']['brier_score'],row) for _,row in sub.iterrows()]
        score,brier_row=min(oo,key=lambda x:x[0])
        provisional.append((scenario,str(best.experiment_id),float(best.cv_roc_auc_mean),str(brier_row.experiment_id),float(score)))
    notebook=ROOT/'notebooks/07_random_forest.ipynb'
    cells=[]
    def md(text): cells.append({'cell_type':'markdown','metadata':{},'source':text.strip().splitlines(keepends=True)})
    def code(source,output=None): cells.append({'cell_type':'code','metadata':{},'source':source.strip().splitlines(keepends=True),'execution_count':None,'outputs':[] if output is None else [output]})
    def image(key):
        if key not in paths: return
        p=paths[key]; rel=p.relative_to(ROOT).as_posix(); code(f'from IPython.display import display, Image\ndisplay(Image(filename=str(root / "{rel}")))',{'output_type':'display_data','metadata':{},'data':{'image/png':base64.b64encode(p.read_bytes()).decode('ascii'),'text/plain':'<Gráfico agregado>'}})
    md('''# 07 — Random Forest: estudo experimental em andamento

Random Forest combina árvores treinadas em amostras bootstrap e escolhas aleatórias de atributos. A média das árvores pode reduzir variância; árvores profundas podem ajustar ruído. A é aplicação completa, B é o controle na população com pedidos e C inclui histórico retrospectivo. C não tem validade prospectiva comprovada devido à ausência das datas do score, alvo e disponibilidade dos atributos.

Usamos os mesmos cinco folds anteriores. One-Hot, imputação e agrupamento de raras são aprendidos dentro do fold; frequência desconhecida recebe zero. Target encoding emprega cross-fitting dentro do treino de cada fold; categorias desconhecidas recebem a média do treino. Árvores não recebem padronização. O teste permanece reservado.''')
    md('''## Representação categórica e hipótese

O One-Hot cria colunas por categoria e ignora categorias desconhecidas; sua expansão altera quantas colunas candidatas a cada divisão vêm de um mesmo atributo. Agrupar categorias raras reduz dimensão, mas pode juntar grupos com riscos diferentes. Frequency encoding é compacto, porém categorias distintas de mesma frequência se tornam indistinguíveis. Target encoding usa médias suavizadas e cross-fitting dentro do treino para evitar usar o próprio alvo na codificação; ainda assim pode ser instável para categorias pouco frequentes. Nenhuma dessas representações implica ordem artificial para CNAE ou natureza jurídica.''')
    code('''from pathlib import Path
import pandas as pd
root = Path.cwd()
if not (root / 'reports').exists(): root = root.parent
registro = pd.read_csv(root / 'reports/experiments/experiment_registry.csv')
rf = registro[(registro.algorithm == 'RandomForestClassifier') & (registro.status == 'concluido')].copy()
colunas = ['scenario','experiment_id','cv_roc_auc_mean','cv_roc_auc_std','validation_roc_auc','validation_average_precision','validation_accuracy','validation_precision','validation_recall','validation_f1','validation_brier_score','validation_log_loss']
print(rf[colunas].round(4).to_string(index=False))''',{'output_type':'stream','name':'stdout','text':df[['scenario','experiment_id','cv_roc_auc_mean','cv_roc_auc_std','validation_roc_auc','validation_average_precision','validation_accuracy','validation_precision','validation_recall','validation_f1','validation_brier_score','validation_log_loss']].round(4).to_string(index=False)+'\n'})
    md('''## Como interpretar e como reproduzir

ROC-AUC mede ordenação, AP resume precisão e recall, e Brier/log loss avaliam probabilidades (menor é melhor). Acurácia, precisão, recall e F1 usam 0,5; avaliar apenas acurácia pode ocultar inadimplentes não detectados. O ponto no gráfico é a média dos cinco folds e a barra indica desvio, não intervalo de confiança. OOB usa árvores que não viram cada registro no bootstrap; como o pré-processamento é ajustado antes do bootstrap, é apenas diagnóstico e não substitui CV. Para target encoding essa ressalva é especialmente importante.

Executar `python -m src.modeling.random_forest_experiments --max-new 2` retoma até duas configurações após verificar os artefatos. `--audit-only` só verifica. Use uma fila por vez. Cada experimento leva 300 árvores por fold e ajuste final; a fila completa pode exigir horas. O notebook não treina automaticamente ao exibir resultados.''')
    for scenario in 'ABC':
        sub=df[df.scenario==scenario]; base=sub[sub.experiment_id==f'{scenario}_RF01_baseline']
        if sub.empty or base.empty: continue
        md(f'## Cenário {scenario} — modelos e resultados\n\nCada experiência altera a configuração indicada e usa o baseline do mesmo cenário, com as mesmas partições. Em C, qualquer resultado é retrospectivo.')
        for _,row in sub.iterrows():
            md('### '+row.experiment_id+'\n\n'+summary_text(row,base.iloc[-1])+'\n\n**Decisão:** observar CV, dispersão, probabilidades e custos conjuntamente; diferenças isoladas não estabelecem superioridade geral.')
            rel=(Path(row.model_path).parent/'cv_results.csv').relative_to(ROOT).as_posix(); folds=pd.read_csv(ROOT/rel)
            keys=['fold','roc_auc','average_precision','brier_score','log_loss','tempo_treino']
            code(f"folds = pd.read_csv(root / '{rel}')\nprint(folds[{keys!r}].round(4).to_string(index=False))",{'output_type':'stream','name':'stdout','text':folds[keys].round(4).to_string(index=False)+'\n'})
        md('O gráfico exibe as sete maiores médias de ROC-AUC em CV mais os modelos de referência; o quadro padronizado contém todos os modelos. Diferenças em validação são exploratórias e a seleção baseada em múltiplos experimentos pode gerar otimismo.')
        image('comparacao_'+scenario)
        if 'arvores_'+scenario in paths:
            md('### Quantidade de árvores\n\nO estudo varia apenas a quantidade de árvores. Aumento de árvores pode estabilizar a média, mas consome mais tempo; os resultados não implicam que mais árvores por si só causem sobreajuste.'); image('arvores_'+scenario)
        if 'importancia_'+scenario in paths:
            md('### Importância por impureza e permutação\n\nA impureza foi agregada ao campo original para evitar distribuir a importância de um atributo entre suas colunas One-Hot. A permutação usa uma amostra de treino e pode estar otimista; a impureza favorece variáveis com muitas divisões. Nenhum método demonstra causalidade.'); image('importancia_'+scenario)
        if 'shap_beeswarm_'+scenario in paths:
            sm=json.loads((ROOT/'reports/experiments/random_forest/shap'/f'{scenario}_RF01_baseline'/'metadata.json').read_text(encoding='utf8'))
            md(f"### SHAP no baseline\n\nO beeswarm e a dependência usam {sm['amostra_treino']} clientes do treino e {sm['referencia_treino']} registros de referência, sem identificadores. Foram excluídos {sm.get('excluidos_por_aditividade',0)} registros por falha de reconstrução; a amostra inicial era estratificada. O método interventional pode combinar atributos correlacionados de forma irreal. Valores são contribuições aditivas na probabilidade da classe positiva; a reconstrução foi verificada nos incluídos. Cor e posição mostram valores codificados, e associação não implica causalidade."); image('shap_beeswarm_'+scenario); image('shap_dependencia_'+scenario)
        for key in sorted(k for k in paths if k.startswith('shap_candidato_'+scenario+'_')):
            model_id=key.removeprefix('shap_candidato_'); sm=json.loads((ROOT/'reports/experiments/random_forest/shap'/model_id/'metadata.json').read_text(encoding='utf8')); md(f"### SHAP do candidato {model_id}\n\nProtocolo interventional com {sm['amostra_treino']} registros e {sm.get('excluidos_por_aditividade',0)} excluídos por falha de reconstrução; as posições não são efeitos causais."); image(key); image('dependencia_candidato_'+model_id)
        md('### Limiar de decisão e curvas\n\nOs limiares foram escolhidos no treino OOF e aplicados à validação. As metas podem não se manter fora do treino; sem custos financeiros informados, não há política operacional definida. À esquerda estão as métricas por limiar no treino; à direita, curvas ROC e precisão-recall na validação.')
        _,th=threshold_data(base.iloc[-1]); lines=[]
        for key in ('f1','f2','balanced_accuracy','recall_0.7','recall_0.8','precision_0.5','precision_0.6'):
            t=th['thresholds_treino_oof'][key]
            if t is None: lines.append(f'- {key}: meta inviável na grade.'); continue
            m=th['validacao'][key]; lines.append(f"- {key}: limiar {t:.2f}; validação: precisão {m['precision']:.3f}, recall {m['recall']:.3f}, FP {m['fp']}, FN {m['fn']}.")
        md('\n'.join(lines)); image('limiares_'+scenario)
        md('Na matriz, falsos negativos são inadimplentes não detectados, enquanto falsos positivos são não inadimplentes classificados como inadimplentes. A matriz abaixo utiliza o limiar padrão 0,5.'); image('confusao_'+scenario)
    if pair:
        md('## Comparação pareada B e C\n\nAs diferenças de ROC-AUC usam os mesmos 111 clientes de validação e bootstrap estratificado com 1.000 repetições. Intervalos que excluem zero sugerem diferença nesta amostra, mas não corrigem múltiplas comparações nem provam causalidade ou validade prospectiva. A remoção de atrasos não comprova ausência de vazamento em outros atributos.\n\n'+'\n'.join(f"- {key}: {v['diferenca_auc']:+.4f}, IC95% [{v['ic95_percentil'][0]:.4f}, {v['ic95_percentil'][1]:.4f}]." for key,v in pair.items() if isinstance(v,dict))+f"\n\nSobreposição entre treino de A e validação de B: {pair['sobreposicao_treino_A_validacao_B']} clientes. "+(f"Modelo A aplicado sem retreino em B: ROC-AUC {pair['A_aplicado_B_auc']:.4f}; A foi treinado em população maior." if 'A_aplicado_B_auc' in pair else 'Aplicação de A em B não realizada por sobreposição.'))
    if not calibrated.empty:
        md('## Calibração de probabilidades\n\nA calibração sigmoid ou isotônica foi ajustada em folds internos com a distribuição original das classes. O quadro apresenta métricas de validação, que não foram usadas para ajustar o calibrador. Isotônica pode ser instável no cenário C. Thresholds calibrados requerem OOF aninhado e ainda não foram escolhidos.')
        md('\n'.join(f"- {r.experiment_id}: ROC-AUC {r.validation_roc_auc:.4f}, AP {r.validation_average_precision:.4f}, Brier {r.validation_brier_score:.4f}, log loss {r.validation_log_loss:.4f}." for _,r in calibrated.iterrows()))
        image('calibracao_A'); image('calibracao_C')
    threshold_lines=[]
    for scenario in ('A','C'):
        for suffix in ('RF01_baseline','RF06_balanced','RF16_balanced_forest'):
            found=df[df.experiment_id==f'{scenario}_{suffix}']
            if found.empty: continue
            r=found.iloc[-1]; _,threshold=threshold_data(r)
            for key,label in [('recall_0.7','recall de 70%'),('precision_0.5','precisão de 50%')]:
                t=threshold['thresholds_treino_oof'][key]
                if t is None: threshold_lines.append(f'{r.experiment_id}: meta {label} não atingida no treino OOF.'); continue
                m=threshold['validacao'][key]; threshold_lines.append(f"{r.experiment_id}: meta {label} no treino, limiar {t:.2f}; precisão na validação {m['precision']:.4f}, recall {m['recall']:.4f}, FP {m['fp']}, FN {m['fn']}.")
    if threshold_lines: md('## Comparação de balanceamento com metas comuns\n\nCada limiar foi determinado no treino OOF do próprio modelo. A meta de treino pode não se repetir na validação; essas escolhas não definem política de crédito.\n\n'+'\n'.join('- '+line for line in threshold_lines))
    md('## Referências provisórias por finalidade\n\nEstas referências são calculadas com resultados internos disponíveis e podem mudar ao terminar a fila. O máximo de muitas tentativas pode ser otimista; não é uma escolha final.\n\n'+'\n'.join(f'- Cenário {s}: maior ROC-AUC CV **{best}** ({auc:.4f}); menor Brier OOF **{brier}** ({score:.4f}).' for s,best,auc,brier,score in provisional))
    md(f'''## Pendências e continuidade

Há {len(df)} modelos concluídos e {len(pending)} configurações planejadas sem resultado concluído. Ausência de execução não demonstra ausência de benefício. Calibrações ou variantes ausentes do registro, explicações adicionais, robustez e comparação final entre algoritmos permanecem pendentes. SMOTENC depende de coerência semântica; não foi aplicado automaticamente. O estudo CatBoost também permanece incompleto.

Fora das configurações concluídas, ainda é necessário investigar ou justificar a dispensa de: representação ordinal apenas para intervalos ordenados; poda `ccp_alpha`; seleção de 25%; alterações de atributos originais versus derivados e de disponibilidade temporal; curvas de aprendizado por tamanho de treino e sementes adicionais; SHAP em candidatos adicionais e explicações locais; intervalos para candidatos adicionais; calibração dos candidatos ainda não avaliados e thresholds calibrados obtidos por OOF aninhado. A comparação entre algoritmos exibida é preliminar por baseline, sem teste e sem diferenças pareadas entre algoritmos. Consulte o checkpoint para as demais configurações individuais pendentes.

`python -m src.modeling.random_forest_report` atualiza gráficos, relatório e quadro. O notebook é gerado apenas se ainda não existir; resultados posteriores devem ser acrescentados conscientemente para preservar alterações manuais. Os artefatos e previsões individuais permanecem locais.''')
    obj={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},'nbformat':4,'nbformat_minor':4}
    if not notebook.exists(): notebook.write_text(json.dumps(obj,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
    else:
        # Não apaga células de usuário; adiciona somente modelos ainda não documentados.
        old=json.loads(notebook.read_text(encoding='utf8')); seen='\n'.join(''.join(c.get('source',[])) for c in old['cells'])
        for _,row in df.iterrows():
            if row.experiment_id not in seen:
                base=df[df.experiment_id==f'{row.scenario}_RF01_baseline'].iloc[-1]
                old['cells'].append({'cell_type':'markdown','metadata':{'praso_random_forest_id':row.experiment_id},'source':('## Resultado adicional — '+row.experiment_id+'\n\n'+summary_text(row,base)).splitlines(keepends=True)})
        notebook.write_text(json.dumps(old,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
    pdfpath=ROOT/'reports/relatorio_random_forest.pdf'
    with PdfPages(pdfpath,metadata={'Title':'Random Forest — estudo parcial Praso','Author':'Projeto Praso'}) as pdf:
        doc=Document(pdf); doc.start('Random Forest — estudo experimental','Resultados de treino e validação; estudo em andamento')
        doc.paragraph('Objetivo','Comparar florestas de árvores com os mesmos cenários e folds dos estudos anteriores. O teste está reservado; os resultados não definem campeão entre algoritmos.')
        doc.paragraph('Cenários','A: aplicação completa; B: aplicação nos clientes com pedidos; C: os mesmos clientes com histórico. C é retrospectivo: as datas do score, alvo e disponibilidade das variáveis não são conhecidas.')
        doc.paragraph('Protocolo','One-Hot desconhecido é ignorado; frequências e categorias raras são aprendidas em cada fold; target encoding emprega cross-fitting interno. Não há escala padrão para árvores. OOB é diagnóstico e não substitui CV, pois transformações são aprendidas antes do bootstrap.')
        doc.paragraph('Representações e limitações','One-Hot amplia o número de colunas e pode alterar a chance de um campo aparecer em cada divisão. Agrupar raras reduz dimensão mas pode reunir riscos distintos; frequency encoding não distingue categorias de frequência igual. Target encoding com cross-fitting e suavização pode ser instável em categorias raras. Nenhum desses métodos impõe ordem artificial a categorias nominais.')
        for scenario in 'ABC':
            sub=df[df.scenario==scenario]; base=sub[sub.experiment_id==f'{scenario}_RF01_baseline']
            if sub.empty or base.empty: continue
            doc.start('Cenário '+scenario+' — experimentos e métricas')
            for _,row in sub.iterrows(): doc.paragraph(row.experiment_id,summary_text(row,base.iloc[-1]))
            for key in ('comparacao_'+scenario,'arvores_'+scenario,'importancia_'+scenario,'shap_beeswarm_'+scenario,'shap_dependencia_'+scenario,'limiares_'+scenario,'confusao_'+scenario):
                if key in paths: doc.image(base64.b64encode(paths[key].read_bytes()).decode('ascii'))
            if 'importancia_'+scenario in paths: doc.paragraph('Interpretação de atributos','Impureza agrupada por campo original e permutação em amostra de treino têm vieses distintos; a primeira pode favorecer atributos com muitas divisões e a segunda pode ser otimista. Associação não é causalidade.')
            if 'shap_beeswarm_'+scenario in paths:
                sm=json.loads((ROOT/'reports/experiments/random_forest/shap'/f'{scenario}_RF01_baseline'/'metadata.json').read_text(encoding='utf8'))
                doc.paragraph('SHAP',f"Beeswarm e dependência usam {sm['amostra_treino']} clientes e referência de {sm['referencia_treino']} registros do treino, sem identificadores. Excluídos por falha de aditividade: {sm.get('excluidos_por_aditividade',0)}. O método interventional pode produzir combinações irreais de atributos correlacionados. A aditividade na probabilidade da classe positiva foi verificada para os incluídos. Não demonstra causalidade.")
            for key in sorted(k for k in paths if k.startswith('shap_candidato_'+scenario+'_')):
                model_id=key.removeprefix('shap_candidato_'); doc.start('SHAP do candidato '+model_id); doc.image(base64.b64encode(paths[key].read_bytes()).decode('ascii'))
                sm=json.loads((ROOT/'reports/experiments/random_forest/shap'/model_id/'metadata.json').read_text(encoding='utf8')); doc.paragraph('Amostra e verificação',f"{sm['amostra_treino']} registros do treino foram incluídos; {sm.get('excluidos_por_aditividade',0)} foram excluídos porque a aditividade não passou na tolerância. Não há interpretação causal.")
                dependence='dependencia_candidato_'+model_id
                if dependence in paths: doc.image(base64.b64encode(paths[dependence].read_bytes()).decode('ascii'))
            _,th=threshold_data(base.iloc[-1])
            for key in ('f1','f2','recall_0.7','precision_0.5'):
                t=th['thresholds_treino_oof'][key]
                if t is not None:
                    v=th['validacao'][key]; doc.paragraph('Threshold '+key,f"Limiar escolhido no treino OOF {t:.2f}; validação: precisão {v['precision']:.4f}, recall {v['recall']:.4f}, falsos positivos {v['fp']} e falsos negativos {v['fn']}. A meta pode não se manter na validação.")
        if pair:
            doc.start('Comparação pareada — B, C e C sem atrasos')
            for key,v in pair.items():
                if isinstance(v,dict): doc.paragraph(key,f"Diferença de ROC-AUC {v['diferenca_auc']:+.4f}; IC bootstrap estratificado de 95% [{v['ic95_percentil'][0]:.4f}, {v['ic95_percentil'][1]:.4f}].")
            doc.paragraph('Limitação',f"Sobreposição entre treino de A e validação de B: {pair['sobreposicao_treino_A_validacao_B']} clientes. Comparações são retrospectivas, não causais; ausência de atrasos não garante ausência de vazamento.")
            if 'A_aplicado_B_auc' in pair: doc.paragraph('A aplicado em B',f"ROC-AUC {pair['A_aplicado_B_auc']:.4f}, sem retreino. O modelo A foi treinado em uma população maior; a diferença não é atribuível apenas aos atributos.")
        if not calibrated.empty:
            doc.start('Calibração com folds internos')
            for _,r in calibrated.iterrows(): doc.paragraph(r.experiment_id,f"ROC-AUC validação {r.validation_roc_auc:.4f}, AP {r.validation_average_precision:.4f}, Brier {r.validation_brier_score:.4f}, log loss {r.validation_log_loss:.4f}. O calibrador foi ajustado dentro do treino, preservando a distribuição das classes.")
            doc.paragraph('Limitação','Isotônica pode ser instável no cenário comportamental pequeno. Thresholds para calibradores dependem de OOF aninhado e não foram estimados.')
            for key in ('calibracao_A','calibracao_C'):
                if key in paths: doc.image(base64.b64encode(paths[key].read_bytes()).decode('ascii'))
        if threshold_lines:
            doc.start('Balanceamento e metas de decisão comparáveis')
            for line in threshold_lines: doc.paragraph('Meta escolhida no treino OOF',line)
            doc.paragraph('Interpretação','As metas são impostas no treino e podem não se manter na validação. Não há custos para definir uma política operacional.')
        doc.start('Comparação preliminar dos três baselines')
        for x in comparisons: doc.paragraph(x['cenario']+' — '+x['algoritmo'],f"ROC-AUC CV {x['roc_auc_cv']:.4f} ± {x['desvio_cv']:.4f}; validação {x['roc_auc_validacao']:.4f}; AP {x['ap_validacao']:.4f}; Brier {x['brier_validacao']:.4f}; log loss {x['log_loss_validacao']:.4f}.")
        doc.paragraph('Interpretação','A comparação usa os mesmos cenários e folds, com transformações próprias de cada algoritmo. Os estudos não estão concluídos; não há campeão ou avaliação de teste.')
        doc.start('Pendências e próximos passos')
        for s,best,auc,brier,score in provisional: doc.paragraph('Referências provisórias — '+s,f'Maior ROC-AUC CV: {best} ({auc:.4f}). Menor Brier OOF: {brier} ({score:.4f}). A seleção entre muitas tentativas pode ser otimista; não é uma escolha definitiva.')
        doc.paragraph('Situação',f'{len(df)} modelos concluídos; {len(pending)} configurações planejadas ainda sem conclusão. A fila usa checkpoints e pode ser retomada. Não confunda ausência de execução com ausência de benefício.')
        doc.paragraph('Pendente','Os métodos e configurações ausentes do registro continuam pendentes, assim como explicações e robustez adicionais e thresholds de calibradores. A definição de um modelo final depende das etapas restantes e da confirmação temporal dos dados.')
        doc.paragraph('Estudos a completar','Representação ordinal para intervalos, poda ccp_alpha baseada no treino, seleção de 25%, originais versus derivados, atributos com disponibilidade temporal duvidosa, curvas de aprendizado, sementes adicionais, SHAP em candidatos adicionais e explicações locais, calibração de candidatos restantes, thresholds calibrados aninhados e comparação pareada entre algoritmos. A fila lista as demais configurações individuais; não trate pendência como ausência de benefício.')
        doc.paragraph('Retomada','No ambiente virtual: python -m src.modeling.random_forest_experiments --max-new 2; depois python -m src.modeling.random_forest_report. Previsões individuais devem permanecer locais.')
        doc.close()
    print('Notebook, PDF e quadro atualizados:',notebook,pdfpath)


if __name__=='__main__': generate()
