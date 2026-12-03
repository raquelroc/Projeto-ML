"""Relatório e notebook de status baseados exclusivamente em resultados existentes."""
import base64
import contextlib
import io
import json
import textwrap
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd
import joblib
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix
from sklearn.calibration import calibration_curve
from src.data_loader import ROOT
from .experiment_tracker import registry
from .catboost_experiments import GROUPS


def read_registry():
    r=registry()
    return r[r.algorithm=='CatBoostClassifier'].copy()


def create_visuals(r):
    for scenario in 'ABC':
        rows=r[(r.scenario==scenario)&(r.status=='concluido')]
        if rows.empty: continue
        output=ROOT/'reports/figures/catboost'/scenario; output.mkdir(parents=True,exist_ok=True)
        rows=rows.sort_values('created_utc').drop_duplicates('experiment_id',keep='last')
        fig,ax=plt.subplots(figsize=(9,max(4,len(rows)*.45))); ax.barh(rows.experiment_id,rows.validation_roc_auc,color='#4c72b0'); ax.errorbar(rows.cv_roc_auc_mean,range(len(rows)),xerr=rows.cv_roc_auc_std,fmt='o',color='#c44e52',label='CV: média ± desvio'); ax.set(xlabel='ROC-AUC',title=f'CatBoost — cenário {scenario}'); ax.legend(); fig.tight_layout(); fig.savefig(output/'experimentos_roc.png',dpi=130); plt.close(fig)
        base=rows[rows.experiment_id==f'{scenario}_CB01_baseline_native']
        if base.empty: continue
        row=base.iloc[-1]; folder=Path(row.model_path).parent
        data=pd.read_csv(folder/'validacao_probabilidades.csv'); y,p=data.alvo,data.probabilidade
        fpr,tpr,_=roc_curve(y,p); fig,ax=plt.subplots(figsize=(7,5)); ax.plot(fpr,tpr,label=f'CatBoost: AUC {row.validation_roc_auc:.3f}'); ax.plot([0,1],[0,1],'--',color='gray'); ax.set(xlabel='Taxa de falsos positivos',ylabel='Recall',title=f'ROC na validação — cenário {scenario}'); ax.legend(); fig.tight_layout(); fig.savefig(output/'baseline_roc.png',dpi=130); plt.close(fig)
        precision,recall,_=precision_recall_curve(y,p); fig,ax=plt.subplots(figsize=(7,5)); ax.plot(recall,precision); ax.set(xlabel='Recall',ylabel='Precisão',title=f'Precisão-recall na validação — cenário {scenario}'); fig.tight_layout(); fig.savefig(output/'baseline_pr.png',dpi=130); plt.close(fig)
        fig,ax=plt.subplots(figsize=(6,4)); mat=confusion_matrix(y,(p>=.5).astype(int),labels=[0,1]); im=ax.imshow(mat,cmap='Blues');
        for i in range(2):
            for j in range(2): ax.text(j,i,str(mat[i,j]),ha='center',va='center')
        ax.set(xticks=[0,1],yticks=[0,1],xlabel='Classe prevista',ylabel='Classe real',title='Matriz de confusão — limiar 0,5'); fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(output/'baseline_confusao.png',dpi=130); plt.close(fig)
        obs,pred=calibration_curve(y,p,n_bins=8,strategy='quantile'); fig,ax=plt.subplots(figsize=(6,4)); ax.plot(pred,obs,'o-',label='CatBoost'); ax.plot([0,1],[0,1],'--',color='gray'); ax.set(xlabel='Probabilidade média',ylabel='Frequência observada',title='Calibração na validação'); ax.legend(); fig.tight_layout(); fig.savefig(output/'baseline_calibracao.png',dpi=130); plt.close(fig)
        fig,ax=plt.subplots(figsize=(7,4)); ax.hist([p[y==0],p[y==1]],bins=15,density=True,label=['Não inadimplente','Inadimplente'],alpha=.6); ax.set(xlabel='Probabilidade estimada',ylabel='Densidade',title='Probabilidades por classe — validação'); ax.legend(); fig.tight_layout(); fig.savefig(output/'baseline_probabilidades.png',dpi=130); plt.close(fig)
    paired=sorted((ROOT/'reports/experiments/catboost/comparacoes').glob('run_*/comparacao.json'))
    if paired:
        data=json.loads(paired[-1].read_text(encoding='utf-8'))
        keys=[k for k in ['A_aplicado_B','B','C','C_sem_atraso'] if k in data]
        labels={'A_aplicado_B':'A aplicado em B','B':'B — aplicação','C':'C — completo','C_sem_atraso':'C — sem atrasos'}
        fig,ax=plt.subplots(figsize=(8,4)); ax.barh([labels[k] for k in keys],[data[k]['metricas']['roc_auc'] for k in keys],color='#4c72b0'); ax.set(xlim=(0,1),xlabel='ROC-AUC na validação comum',title='Comparação preliminar nos mesmos clientes'); fig.tight_layout(); fig.savefig(ROOT/'reports/figures/catboost/comparacao_pareada.png',dpi=130); plt.close(fig)


def table(df):
    cols=list(df.columns); return '\n'.join(['| '+' | '.join(map(str,cols))+' |','| '+' | '.join(['---']*len(cols))+' |']+['| '+' | '.join(map(str,row))+' |' for row in df.itertuples(index=False,name=None)])


def write_report(r):
    good=r[r.status=='concluido'].copy()
    fields=['scenario','experiment_id','cv_roc_auc_mean','cv_roc_auc_std','validation_roc_auc','validation_average_precision','validation_accuracy','validation_recall','validation_precision','validation_brier_score','validation_log_loss']
    output=good.reindex(columns=fields).round(4)
    tempos=[]
    for s in 'ABC':
        row=good[good.experiment_id==f'{s}_CB01_baseline_native']
        if len(row):
            metrics=json.loads((Path(row.iloc[-1].model_path).parent/'metrics.json').read_text(encoding='utf-8'))
            tempos.append(f"{s}: {metrics['tempo_total_segundos']:.1f}s")
    custo='; '.join(tempos) if tempos else 'ainda não mensurado'
    dummy=registry(); dummy=dummy[(dummy.algorithm=='DummyClassifier')&(dummy.status=='concluido')][['scenario','validation_roc_auc','validation_brier_score']].copy()
    lr=registry(); lr=lr[(lr.algorithm=='LogisticRegression')&(lr.status=='concluido')&lr.experiment_id.isin(['A_LR01_baseline','B_LR01_baseline','C_LR01_baseline','A_LR07_rare_20','B_LR10_l2_01','C_LR13_tuned','C_LR10_l2_001'])][['scenario','experiment_id','cv_roc_auc_mean','cv_roc_auc_std','validation_roc_auc','validation_average_precision','validation_accuracy','validation_balanced_accuracy','validation_precision','validation_recall','validation_f1','validation_ks','validation_brier_score','validation_log_loss']]
    metrica_cols=['cv_roc_auc_mean','cv_roc_auc_std','validation_roc_auc','validation_average_precision','validation_accuracy','validation_balanced_accuracy','validation_precision','validation_recall','validation_f1','validation_ks','validation_brier_score','validation_log_loss']
    blocos=[]
    for s in 'ABC':
        bloco=pd.concat([lr[lr.scenario==s],good[good.scenario==s].reindex(columns=lr.columns)],ignore_index=True)
        blocos.extend(['### Cenário '+s,table(bloco[['experiment_id']+metrica_cols].round(4)) if len(bloco) else 'Nenhuma execução concluída.',''])
    detalhes=[]
    for _,item in good.iterrows():
        folder=Path(item.model_path).parent
        info=json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
        details_model=joblib.load(item.model_path); prep=details_model.preparer_
        dimension=len(prep.columns_) if prep.representation=='native' else len(prep.numeric_)+len(prep.encoder_.get_feature_names_out())
        detalhes.append({'id':item.experiment_id,'representação':prep.representation,'atributos':len(prep.columns_),'dimensão_final':dimension,'categóricas':len(prep.categoricals_),'árvores':info['arvores'],'tempo_final_s':round(info['tempo_treino_segundos'],1),'classes_antes':str(info['contagens_antes']),'classes_depois':str(info['contagens_apos'])})
    paired=sorted((ROOT/'reports/experiments/catboost/comparacoes').glob('run_*/comparacao.json'))
    if paired:
        comparison=json.loads(paired[-1].read_text(encoding='utf-8'))
        details=[f"CatBoost A aplicado sem retreino à validação B: ROC-AUC {comparison['A_aplicado_B']['metricas']['roc_auc']:.4f}, n={comparison['A_aplicado_B']['n']}. A foi treinado em população maior que B."]
        if 'C_menos_B' in comparison:
            delta=comparison['C_menos_B']; details.append(f"Diferença pareada C − B de ROC-AUC: {delta['diferenca_auc']:.4f}; IC bootstrap estratificado de 95% [{delta['ic95_percentil'][0]:.4f}, {delta['ic95_percentil'][1]:.4f}] com {comparison['bootstrap_repeticoes']} reamostragens.")
        if 'C_completo_menos_sem_atraso' in comparison:
            delta=comparison['C_completo_menos_sem_atraso']; details.append(f"Em C, completo: ROC-AUC {comparison['C']['metricas']['roc_auc']:.4f}; sem atributos de atraso: {comparison['C_sem_atraso']['metricas']['roc_auc']:.4f}. Diferença pareada {delta['diferenca_auc']:.4f}; IC 95% [{delta['ic95_percentil'][0]:.4f}, {delta['ic95_percentil'][1]:.4f}]. A ablação não comprova ausência de vazamento nos demais atributos.")
        if 'C_sem_atraso_menos_B' in comparison:
            delta=comparison['C_sem_atraso_menos_B']; details.append(f"C sem atrasos menos B: diferença {delta['diferenca_auc']:.4f}; IC bootstrap 95% [{delta['ic95_percentil'][0]:.4f}, {delta['ic95_percentil'][1]:.4f}]. O intervalo inclui zero; a vantagem não é conclusiva.")
        details.append(comparison['aviso']); pareada=' '.join(details)
    else: pareada='A comparação pareada ainda não foi executada.'
    native_A=good[good.experiment_id=='A_CB01_baseline_native']
    onehot_A=good[good.experiment_id=='A_CB02_onehot']
    if len(native_A) and len(onehot_A):
        nat,enc=native_A.iloc[-1],onehot_A.iloc[-1]
        mn,mo=joblib.load(nat.model_path),joblib.load(enc.model_path)
        nn=len(mn.preparer_.columns_); no=len(mo.preparer_.numeric_)+len(mo.preparer_.encoder_.get_feature_names_out())
        jn=json.loads((Path(nat.model_path).parent/'metadata.json').read_text(encoding='utf-8')); jo=json.loads((Path(enc.model_path).parent/'metadata.json').read_text(encoding='utf-8'))
        representacao=f"No cenário A, categorias nativas: ROC-AUC CV {nat.cv_roc_auc_mean:.4f} e validação {nat.validation_roc_auc:.4f}; one-hot externo: CV {enc.cv_roc_auc_mean:.4f} e validação {enc.validation_roc_auc:.4f}. A representação nativa tem {nn} atributos, e o one-hot resulta em {no} colunas. Os ajustes finais levaram {jn['tempo_treino_segundos']:.1f}s e {jo['tempo_treino_segundos']:.1f}s, respectivamente; tempos dependem do ambiente. A comparação altera a representação, preservando os parâmetros principais, e não estabelece regra universal para outras bases."
    else: representacao='A comparação de categorias nativas e one-hot externo ainda não foi concluída.'
    cbase=good[good.experiment_id=='C_CB01_baseline_native']; cdepth=good[good.experiment_id=='C_CB09_depth_4']
    if len(cbase) and len(cdepth):
        a,b=cbase.iloc[-1],cdepth.iloc[-1]
        profundidade=f"Em C, profundidade 6 do baseline: ROC-AUC CV {a.cv_roc_auc_mean:.4f} e validação {a.validation_roc_auc:.4f}; profundidade 4: CV {b.cv_roc_auc_mean:.4f} e validação {b.validation_roc_auc:.4f}. Somente a profundidade foi alterada; dois pontos não estabelecem um valor ótimo."
    else: profundidade='O estudo de profundidade ainda não foi concluído.'
    importance=ROOT/'reports/experiments/catboost/importancia_agregada_A.csv'
    if importance.exists():
        top=pd.read_csv(importance).head(5)
        interpretacao='Os cinco maiores atributos por PredictionValuesChange no baseline A foram: '+', '.join(top.atributo.astype(str))+'. A média absoluta SHAP foi calculada em 30 clientes do treino e está na escala raw score; não é efeito causal nem percentual de probabilidade.'
    else: interpretacao='A análise agregada de importância ainda não foi concluída.'
    report=['# CatBoost — estudo em andamento','',
        '## Objetivo e protocolo','Estudo por cenário A (aplicação completa), B (aplicação pareada) e C (comportamental retrospectivo). Os folds e manifesto anteriores foram mantidos; as features e vocabulários são ajustados no treino de cada fold. O conjunto de teste não é avaliado.','',
        '## Modelo e preparação','CatBoost trata categorias nativamente; códigos e faixas permanecem como texto, numéricas não são escalonadas e ausências categóricas recebem categoria explícita. O baseline usa 500 iterações, profundidade 6, taxa 0,03, L2=3, CPU, duas threads e nenhuma reamostragem. O one-hot externo é apenas uma comparação experimental; a documentação do CatBoost recomenda o tratamento categórico nativo como padrão.','',
        'O early stopping implementado seleciona a quantidade de árvores em uma subdivisão interna do treino de cada fold e reajusta no fold completo antes da avaliação externa; sua execução ainda depende das configurações concluídas. A validação externa nunca é usada para selecionar a quantidade de árvores.','',
        '## Representação categórica',representacao,'',
        '## Profundidade das árvores',profundidade,'',
        '## Referência Dummy reutilizada',table(dummy.round(4)),'',
        '## Execuções CatBoost concluídas',table(output),'',
        '## Execuções interrompidas ou falhas',table(r[r.status!='concluido'][['scenario','experiment_id','status']]) if (r.status!='concluido').any() else 'Nenhuma execução interrompida ou falha registrada.','A primeira tentativa de B foi interrompida para corrigir a regra da ablação sem atrasos; não gerou métricas. Uma nova execução de B foi concluída.','',
        '## Dimensionalidade, custo e balanceamento',table(pd.DataFrame(detalhes)) if detalhes else 'Nenhuma execução concluída.','',
        '## Comparação preliminar por cenário — regressão logística e CatBoost',*blocos,
        'As referências são apresentadas na mesma partição por cenário para contextualização preliminar, não para declarar o melhor algoritmo. Uma comparação final depende da conclusão dos estudos e do teste reservado.','',
        '## População comum e comparação pareada',pareada,'',
        '## Limitações e pendências','O cenário C é retrospectivo: não estão documentadas as datas do score, do desfecho nem da disponibilidade dos atrasos. Ordenação interna do CatBoost não resolve essa ausência. A maioria dos clientes com pedidos apresenta apenas três registros, e cinco textos de credores ultrapassam a quantidade descrita na documentação após parsing.','',
        f'O estudo ainda não está completo. Tempo total medido dos baselines com cinco folds e ajuste final: {custo}. A execução integral de dezenas de configurações e buscas de 30 tentativas por cenário teria custo elevado nesta CPU; por isso não foi forçada nesta etapa.',
        'Consulte o registro central e a fila versionada para identificar os experimentos executados e pendentes. Foram estudados limiares OOF dos três baselines, com F1, F2, acurácia balanceada e metas de precisão e recall; os resultados e gráficos constam no PDF e no notebook. Outras configurações de pesos, reamostragem e categorias, profundidade, regularização, early stopping, outras ablações, seleção supervisionada, buscas amplas, calibração e interpretabilidade completa permanecem pendentes. Não há previsão, métrica ou análise de erros de teste.','',
        '## Interpretabilidade',interpretacao,'Importância não implica causalidade e atributos correlacionados podem compartilhar importância. Uma interpretação completa, permutação e análise de interações ainda exigem estudo específico.','',
        'O pipeline persistido recebe atributos determinísticos e listas auxiliares; a interface geral de inferência a partir dos dados brutos não está pronta.','',
        '## Fontes','- [Documentação oficial: atributos categóricos](https://catboost.ai/docs/en/features/categorical-features).','- [Documentação oficial: detecção de sobreajuste](https://catboost.ai/docs/en/references/training-parameters/overfitting-detection).','- Manifesto, folds e registro locais; relatórios anteriores da regressão logística.']
    path=ROOT/'reports/relatorio_catboost.md'; path.write_text('\n'.join(report)+'\n',encoding='utf-8')
    return report


def write_pdf(report):
    path=ROOT/'reports/relatorio_catboost.pdf'
    with PdfPages(path) as pdf:
        lines=[]
        def flush():
            if not lines: return
            fig=plt.figure(figsize=(8.27,11.69)); fig.text(.07,.96,'PRASO • CatBoost • estudo em andamento',fontsize=9,color='#235d85',weight='bold'); fig.text(.07,.925,'\n'.join(lines),family='DejaVu Sans Mono',fontsize=8.2,va='top',linespacing=1.35); pdf.savefig(fig); plt.close(fig); lines.clear()
        for block in report:
            raw_lines=block.split('\n')
            if len(raw_lines)>2 and raw_lines[0].startswith('|') and raw_lines[1].startswith('| ---'):
                header=[x.strip() for x in raw_lines[0].strip('|').split('|')]
                formatted=[]
                for raw in raw_lines[2:]:
                    values=[x.strip() for x in raw.strip('|').split('|')]
                    for start in range(0,len(header),3):
                        formatted.append(' | '.join(f'{k}: {v}' for k,v in zip(header[start:start+3],values[start:start+3])))
                    formatted.append('')
                raw_lines=formatted
            for line in raw_lines:
                for wrapped in (textwrap.wrap(line.lstrip('# '),width=94,break_long_words=False,break_on_hyphens=False) or ['']):
                    if len(lines)>=50: flush()
                    lines.append(wrapped)
        flush()
        for s in 'ABC':
            for name in ['baseline_roc.png','baseline_pr.png','baseline_confusao.png','baseline_calibracao.png','baseline_probabilidades.png','experimentos_roc.png','importancia_nativa.png','shap_agregado.png']:
                p=ROOT/'reports/figures/catboost'/s/name
                if not p.exists(): continue
                fig=plt.figure(figsize=(8.27,11.69)); fig.text(.08,.94,f'Cenário {s} — {name.replace("_"," ").replace(".png","")}',fontsize=13,weight='bold'); ax=fig.add_axes([.08,.22,.84,.65]); ax.imshow(plt.imread(p)); ax.axis('off'); pdf.savefig(fig); plt.close(fig)
        p=ROOT/'reports/figures/catboost/comparacao_pareada.png'
        if p.exists():
            fig=plt.figure(figsize=(8.27,11.69)); fig.text(.08,.94,'Comparação na população comum — validação',fontsize=13,weight='bold'); ax=fig.add_axes([.08,.22,.84,.65]); ax.imshow(plt.imread(p)); ax.axis('off'); pdf.savefig(fig); plt.close(fig)
    return path


def write_notebook(r):
    cells=[]
    def md(s): cells.append({'cell_type':'markdown','metadata':{},'source':s.strip().splitlines(keepends=True)})
    def code(s,text=''): cells.append({'cell_type':'code','metadata':{},'source':s.strip().splitlines(keepends=True),'execution_count':sum(c['cell_type']=='code' for c in cells)+1,'outputs':[{'output_type':'stream','name':'stdout','text':text.splitlines(keepends=True)}] if text else []})
    md('# 06 — CatBoost: estudo em andamento\n\nEste notebook consulta resultados reais já persistidos. Não é uma comparação final entre algoritmos. O teste segue reservado e o cenário comportamental é retrospectivo.')
    md('## Protocolo e preparação\n\nCategorias são textuais e preservam CNAE e intervalos; numéricas não são escaladas. O construtor de vocabulários é ajustado em cada fold. Ausências categóricas, raras e desconhecidas são distintas. Os folds e o manifesto foram auditados; B e C compartilham os clientes. O CatBoost utiliza tratamento categórico próprio, que não substitui uma ordem temporal válida.')
    code('''from pathlib import Path
import sys
root = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "modeling").exists()), None)
if root is None: raise FileNotFoundError("Execute na raiz do projeto ou em notebooks/.")
if str(root) not in sys.path: sys.path.insert(0,str(root))
import pandas as pd
from src.modeling.experiment_tracker import registry
registro=registry()
cat=registro[registro.algorithm == "CatBoostClassifier"]
print(cat.groupby(["scenario", "status"]).size().to_string())''',r.groupby(['scenario','status']).size().to_string()+'\n' if not r.empty else 'Nenhuma execução concluída.\n')
    md('## CB00 — Referência Dummy\n\nA referência da regressão logística é reutilizada após conferência dos hashes e folds. Não se duplica o modelo. Com `strategy="prior"`, ROC-AUC é 0,5; Brier e demais métricas dependem da prevalência.')
    md('## CB01 — Baseline nativo\n\nPergunta: como o CatBoost se comporta com categorias nativas sem reamostragem? Configuração fixa: 500 árvores, profundidade 6, learning rate 0,03, L2=3. A tabela apresenta apenas execuções concluídas, CV no treino e métricas na validação externa. Não há early stopping neste baseline.')
    good=r[(r.status=='concluido') & r.experiment_id.str.contains('CB01_baseline_native',na=False)]
    cols=['scenario','experiment_id','cv_roc_auc_mean','cv_roc_auc_std','validation_roc_auc','validation_average_precision','validation_accuracy','validation_recall','validation_precision','validation_brier_score']
    code('''cols=["scenario","experiment_id","cv_roc_auc_mean","cv_roc_auc_std","validation_roc_auc","validation_average_precision","validation_accuracy","validation_recall","validation_precision","validation_brier_score"]
print(cat[(cat.status=="concluido") & cat.experiment_id.str.contains("CB01_baseline_native",na=False)][cols].round(4).to_string(index=False))''',good.reindex(columns=cols).round(4).to_string(index=False)+'\n')
    for s in 'ABC':
        p=ROOT/'reports/figures/catboost'/s/'baseline_roc.png'
        if p.exists():
            linha=good[good.scenario==s].iloc[-1]
            cuidado=' No limiar 0,5 nenhum inadimplente foi identificado; isso não implica ROC-AUC zero, pois ROC-AUC avalia ordenação em todos os limiares.' if linha.validation_recall==0 else ''
            md(f'### Cenário {s} — curva ROC na validação\n\nA execução observou ROC-AUC CV de {linha.cv_roc_auc_mean:.4f} ± {linha.cv_roc_auc_std:.4f} e ROC-AUC de validação de {linha.validation_roc_auc:.4f}. O recall no limiar 0,5 foi {linha.validation_recall:.4f}; Brier foi {linha.validation_brier_score:.4f}.{cuidado} Esses valores descrevem este baseline e não demonstram causalidade ou validade prospectiva; em C a limitação temporal é especialmente importante.')
            source=f'from IPython.display import display, Image\ndisplay(Image(filename=str(root / "reports/figures/catboost/{s}/baseline_roc.png")))'
            cells.append({'cell_type':'code','metadata':{},'source':source.splitlines(keepends=True),'execution_count':sum(c['cell_type']=='code' for c in cells)+1,'outputs':[{'output_type':'display_data','metadata':{},'data':{'image/png':base64.b64encode(p.read_bytes()).decode('ascii'),'text/plain':'<Curva ROC agregada>'}}]})
    native=r[(r.status=='concluido') & r.experiment_id.eq('A_CB01_baseline_native')]
    onehot=r[(r.status=='concluido') & r.experiment_id.eq('A_CB02_onehot')]
    if len(native) and len(onehot):
        a,b=native.iloc[-1],onehot.iloc[-1]
        md(f'## CB02 — Categorias nativas versus one-hot no cenário A\n\nA comparação altera a representação categórica, mantendo os parâmetros principais do baseline. Com categorias nativas, ROC-AUC CV foi {a.cv_roc_auc_mean:.4f} e validação {a.validation_roc_auc:.4f}; com one-hot externo, CV foi {b.cv_roc_auc_mean:.4f} e validação {b.validation_roc_auc:.4f}. O resultado é específico desta amostra e não garante que uma representação seja superior em outros cenários.')
        img=ROOT/'reports/figures/catboost/A/experimentos_roc.png'
        if img.exists():
            source='from IPython.display import display, Image\ndisplay(Image(filename=str(root / "reports/figures/catboost/A/experimentos_roc.png")))'
            cells.append({'cell_type':'code','metadata':{},'source':source.splitlines(keepends=True),'execution_count':sum(c['cell_type']=='code' for c in cells)+1,'outputs':[{'output_type':'display_data','metadata':{},'data':{'image/png':base64.b64encode(img.read_bytes()).decode('ascii'),'text/plain':'<Comparação agregada>'}}]})
    shap_path=ROOT/'reports/figures/catboost/A/shap_agregado.png'
    if shap_path.exists():
        md('## Interpretação — SHAP agregado do baseline A\n\nAs médias absolutas foram calculadas em uma amostra de 30 clientes do treino e não exibem registros individuais. Os valores estão na escala de raw score/log-odds; não são pontos percentuais de probabilidade. Importância não indica causalidade e pode ser compartilhada por atributos correlacionados.')
        source='from IPython.display import display, Image\ndisplay(Image(filename=str(root / "reports/figures/catboost/A/shap_agregado.png")))'
        cells.append({'cell_type':'code','metadata':{},'source':source.splitlines(keepends=True),'execution_count':sum(c['cell_type']=='code' for c in cells)+1,'outputs':[{'output_type':'display_data','metadata':{},'data':{'image/png':base64.b64encode(shap_path.read_bytes()).decode('ascii'),'text/plain':'<SHAP agregado>'}}]})
    cbase=r[(r.status=='concluido') & r.experiment_id.eq('C_CB01_baseline_native')]
    depth=r[(r.status=='concluido') & r.experiment_id.eq('C_CB09_depth_4')]
    if len(cbase) and len(depth):
        a,b=cbase.iloc[-1],depth.iloc[-1]
        md(f'## CB09 — Profundidade em C\n\nO estudo troca apenas a profundidade 6 do baseline por 4, mantendo os demais parâmetros principais. O baseline obteve ROC-AUC CV {a.cv_roc_auc_mean:.4f} e validação {a.validation_roc_auc:.4f}; profundidade 4 obteve CV {b.cv_roc_auc_mean:.4f} e validação {b.validation_roc_auc:.4f}. A comparação é restrita a duas profundidades e não identifica um valor ótimo.')
        img=ROOT/'reports/figures/catboost/C/experimentos_roc.png'
        if img.exists():
            source='from IPython.display import display, Image\ndisplay(Image(filename=str(root / "reports/figures/catboost/C/experimentos_roc.png")))'
            cells.append({'cell_type':'code','metadata':{},'source':source.splitlines(keepends=True),'execution_count':sum(c['cell_type']=='code' for c in cells)+1,'outputs':[{'output_type':'display_data','metadata':{},'data':{'image/png':base64.b64encode(img.read_bytes()).decode('ascii'),'text/plain':'<Comparação de configurações>'}}]})
    paired=sorted((ROOT/'reports/experiments/catboost/comparacoes').glob('run_*/comparacao.json'))
    if paired:
        info=json.loads(paired[-1].read_text(encoding='utf-8'))
        if 'C_completo_menos_sem_atraso' in info:
            delta=info['C_completo_menos_sem_atraso']; comp=info['C']['metricas']['roc_auc']; sem=info['C_sem_atraso']['metricas']['roc_auc']
            md(f'## CB15 — Ablação sem atributos de atraso\n\nO estudo remove contagens, proporções, faixas e indicadores de atrasos ou pagamentos em dia; os demais parâmetros permanecem os do baseline C. Na mesma validação, ROC-AUC foi {comp:.4f} com todas as features e {sem:.4f} sem esse grupo. A diferença pareada foi {delta["diferenca_auc"]:.4f}, com IC bootstrap de 95% [{delta["ic95_percentil"][0]:.4f}, {delta["ic95_percentil"][1]:.4f}].\n\nA diferença sugere dependência do desempenho em relação a esse grupo de informações nesta amostra retrospectiva. Ela não demonstra causalidade nem garante que os demais atributos estejam livres de vazamento temporal.')
        img=ROOT/'reports/figures/catboost/comparacao_pareada.png'
        if img.exists():
            md('## Comparação pareada em B e C\n\nA figura compara CatBoost A aplicado sem retreino aos clientes de B, o baseline B, o baseline C e a ablação de C. Todos usam os mesmos clientes de validação, mas A foi treinado em uma população maior. A comparação é preliminar e retrospectiva.')
            source='from IPython.display import display, Image\ndisplay(Image(filename=str(root / "reports/figures/catboost/comparacao_pareada.png")))'
            cells.append({'cell_type':'code','metadata':{},'source':source.splitlines(keepends=True),'execution_count':sum(c['cell_type']=='code' for c in cells)+1,'outputs':[{'output_type':'display_data','metadata':{},'data':{'image/png':base64.b64encode(img.read_bytes()).decode('ascii'),'text/plain':'<Comparação pareada agregada>'}}]})
    md('## Estudos adicionais e pendências\n\nAs configurações individuais disponíveis estão em `src/modeling/catboost_experiments.py`; somente as presentes na tabela abaixo foram concluídas. A ablação sem atrasos remove também contagens de pagamentos em dia e classificáveis. SMOTENC não é aplicado sem garantia de coerência de contagens, proporções e hierarquias. A busca de 30 configurações por cenário, calibração, thresholds, seleção supervisionada, SHAP e comparação pareada devem ser documentadas como pendentes quando não executadas.')
    good=r[r.status=='concluido']
    code('''print(cat[cat.status=="concluido"][cols].round(4).to_string(index=False))''',good.reindex(columns=cols).round(4).to_string(index=False)+'\n')
    md('## Modelos e artefatos persistidos\n\nCada execução concluída possui pipeline Joblib, modelo nativo `.cbm`, metadados, parâmetros, métricas, folds e probabilidades de validação em armazenamento local. O pipeline ainda depende da preparação determinística anterior; não é uma interface geral para dados brutos. Previsões individuais não devem ser compartilhadas publicamente.')
    code('''print(cat[cat.status=="concluido"][["experiment_id","model_path"]].to_string(index=False))''',good[['experiment_id','model_path']].to_string(index=False)+'\n')
    md('## Reproduzir sem usar o teste\n\nAtive o ambiente virtual do projeto. Execute `python -m src.modeling.catboost_audit` e `python -m src.modeling.catboost_experiments --baseline`. Para uma configuração específica, use `--scenario C --only CB15_sem_atraso`. Consulte `reports/relatorio_catboost.md` quanto ao custo e às pendências. Os pipelines recebem dados determinísticos e listas auxiliares; não são uma interface geral validada para dados brutos.')
    notebook={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},'nbformat':4,'nbformat_minor':4}
    path=ROOT/'notebooks/06_catboost.ipynb'; path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')


def main():
    r=read_registry(); create_visuals(r)
    columns=pd.read_csv(ROOT/'reports/quadro_padronizado_regressao_logistica.csv',nrows=0).columns
    r.reindex(columns=columns).to_csv(ROOT/'reports/quadro_padronizado_catboost.csv',index=False,encoding='utf-8')
    report=write_report(r); write_pdf(report)
    from .catboost_explicativo import DESCRICOES, dados, gerar_figuras, pdf_detalhado
    if set(DESCRICOES).issubset(set(r[r.status=='concluido'].experiment_id)):
        rows, paired=dados(); paths=gerar_figuras(rows,paired); pdf_detalhado(rows,paired,paths)
    from .catboost_notebook_progress import sync
    sync()
    print('Relatórios, quadro padronizado e notebook atualizados; conclusões limitadas ao executado.')


if __name__=='__main__': main()
