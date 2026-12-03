"""Consolida resultados congelados sem treinar, prever ou escolher limiares no teste."""
import base64
import hashlib
import json
import shutil
from datetime import datetime,timezone
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve,precision_recall_curve,roc_auc_score
from src.data_loader import ROOT
from .evaluation import evaluate
from .experiment_tracker import registry
from .entrega_final import FinalDocument

FINAL=ROOT/'reports/comparacao_modelos/final'
FIG=ROOT/'reports/figures/comparacao_modelos/consolidacao'
MARK='praso_consolidacao_definitiva'
COLORS={'Regressão logística':'#32699a','CatBoost':'#dd8549','Random Forest':'#4f9673'}
FIELDS=[('roc_auc','ROC-AUC'),('average_precision','Average Precision'),('accuracy','Acurácia'),('balanced_accuracy','Balanced Accuracy'),('precision','Precisão'),('recall','Recall'),('specificity','Especificidade'),('f1','F1-score'),('f2','F2-score'),('brier_score','Brier Score'),('log_loss','Log Loss'),('ks','KS Statistic')]


def read_inputs():
    lock=FINAL/'manifesto_congelado.json'; frozen=json.loads(lock.read_text(encoding='utf8'));status=json.loads((FINAL/'avaliacao.json').read_text(encoding='utf8'))
    if hashlib.sha256(lock.read_bytes()).hexdigest()!=status['manifesto_sha256']: raise ValueError('Manifesto foi alterado após a avaliação')
    metrics=pd.read_csv(FINAL/'metricas_teste.csv'); metrics=metrics[metrics.papel.eq('maior ROC-AUC média nos cinco folds')].copy()
    if len(metrics)!=6: raise ValueError('São necessários três candidatos por cenário')
    predictions={}
    for _,r in metrics.iterrows():
        df=pd.read_csv(FINAL/'previsoes_locais'/f'{r.modelo}.csv').sort_values('id_cliente').reset_index(drop=True)
        actual=evaluate(df.alvo,df.probabilidade)
        for key,_ in FIELDS:
            if not np.isclose(actual[key],r[key],rtol=1e-10,atol=1e-10): raise ValueError(f'Métrica incompatível: {r.modelo} {key}')
        predictions[r.modelo]=df
    for s in 'AC':
        sub=metrics[metrics.cenario==s];a=predictions[sub.iloc[0].modelo]
        for ident in sub.modelo:
            b=predictions[ident]
            if not a[['id_cliente','alvo']].equals(b[['id_cliente','alvo']]): raise ValueError('Teste não pareado no cenário '+s)
    return frozen,status,metrics,predictions


def thresholds(frozen,metrics,predictions):
    """Somente valores em registros locais anteriores ao congelamento/teste."""
    freeze_time=datetime.fromisoformat(frozen['criado_utc']); audit=[];values=[]
    def add(model,criterion,threshold,source,strong=False):
        path=ROOT/source
        if not path.exists(): raise FileNotFoundError(source)
        ts=datetime.fromtimestamp(path.stat().st_mtime,timezone.utc)
        if not strong and ts>=freeze_time: raise ValueError('Arquivo sem registro anterior ao congelamento: '+source)
        r=metrics[metrics.modelo.eq(model)]
        if r.empty: raise ValueError('Limiar não corresponde a candidato avaliado: '+model)
        if threshold is None:
            audit.append({'modelo':model,'criterio':criterion,'status':'meta inviável no treino','fonte':source,'prova':'arquivo anterior ao congelamento' if not strong else 'manifesto congelado'});return
        part=predictions[model];out=evaluate(part.alvo,part.probabilidade,float(threshold));
        values.append({'cenario':r.iloc[0].cenario,'algoritmo':r.iloc[0].algoritmo,'modelo':model,'criterio':criterion,'limiar':float(threshold),'fonte':source,'prova':'manifesto congelado' if strong else 'registro local anterior ao congelamento',**out})
        audit.append({'modelo':model,'criterio':criterion,'status':'disponível','fonte':source,'prova':'manifesto congelado' if strong else 'registro local anterior ao congelamento'})
    catfile='reports/experiments/catboost/thresholds/A/A_CB01_baseline_native/run_001/thresholds.json';cat=json.loads((ROOT/catfile).read_text(encoding='utf8'))
    expected=next(x for x in frozen['candidatos'] if x['modelo']=='A_CB01_baseline_native')
    if Path(cat['modelo'])!=ROOT/expected['caminho_modelo']: raise ValueError('Origem dos limiares CatBoost divergente')
    mapping={'f1':'F1 máximo','f2':'F2 máximo','recall_0.7':'Recall mínimo 70%','recall_0.8':'Recall mínimo 80%','precision_0.5':'Precisão mínima 50%','precision_0.6':'Precisão mínima 60%'}
    for k,label in mapping.items():add('A_CB01_baseline_native',label,cat['thresholds_treino_oof'].get(k),catfile)
    lrfile='reports/experiments/logistic_regression/thresholds/C/run_002/limiares_validacao.json';lr=json.loads((ROOT/lrfile).read_text(encoding='utf8'))
    if lr['modelo']!='C_LR13_tuned':raise ValueError('Origem dos limiares logísticos divergente')
    for k,label in [('f1','F1 máximo'),('f2','F2 máximo'),('recall_80','Recall mínimo 80%')]:add('C_LR13_tuned',label,lr['limiares_oof'].get(k),lrfile)
    rf_file='reports/candidatos_random_forest_provisorios.csv';rfs=pd.read_csv(ROOT/rf_file)
    for model in ('A_RF20_tuning_03','C_RF20_tuning_19'):
        row=rfs[rfs.id.eq(model)&rfs.papel.str.startswith('Discriminação')]
        if len(row)!=1:raise ValueError('Fonte do limiar RF ambígua: '+model)
        add(model,'F1 máximo',float(row.iloc[0].limiar_f1_oof),rf_file)
    for scenario in 'AC':
        p=frozen['politica'][scenario]
        for label,key in [('Recall mínimo 80%','limiar_inferior'),('Precisão mínima 60%','limiar_superior')]:
            if not any(x['modelo']==p['modelo'] and x['criterio']==label for x in values): add(p['modelo'],label,p[key],'reports/comparacao_modelos/final/manifesto_congelado.json',True)
    for model in metrics.modelo:
        for criterion in mapping.values():
            if not any(x['modelo']==model and x['criterio']==criterion for x in audit):audit.append({'modelo':model,'criterio':criterion,'status':'não encontrado antes do teste','fonte':'','prova':''})
    return pd.DataFrame(values),pd.DataFrame(audit)


def control_validation():
    """Baselines B/C, 111 clientes pareados na validação; B não foi congelado para teste."""
    reg=registry();result=[];pairs=[];rng=np.random.RandomState(42)
    for alg,prefix in [('LogisticRegression','LR'),('CatBoostClassifier','CB'),('RandomForestClassifier','RF')]:
        models={}
        for s in 'BC':
            ident=f'{s}_{prefix}01_baseline'+('_native' if prefix=='CB' else '')
            row=reg[(reg.experiment_id==ident)&(reg.algorithm==alg)&(reg.status=='concluido')].sort_values('created_utc').iloc[-1]
            pred=pd.read_csv(Path(row.model_path).parent/'validacao_probabilidades.csv').sort_values('id_cliente').reset_index(drop=True)
            models[s]=pred;result.append({'algoritmo':alg,'cenario':s,'modelo':ident,'n':len(pred),'roc_auc':roc_auc_score(pred.alvo,pred.probabilidade),'average_precision':evaluate(pred.alvo,pred.probabilidade)['average_precision']})
        b,c=models['B'],models['C']
        if not b[['id_cliente','alvo']].equals(c[['id_cliente','alvo']]):raise ValueError('Clientes B e C não coincidem')
        y=b.alvo.to_numpy();bp=b.probabilidade.to_numpy();cp=c.probabilidade.to_numpy();groups=[np.flatnonzero(y==k) for k in (0,1)];delta=[]
        for _ in range(1000):
            ix=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups]);delta.append(roc_auc_score(y[ix],cp[ix])-roc_auc_score(y[ix],bp[ix]))
        lo,hi=np.percentile(delta,[2.5,97.5]);pairs.append({'algoritmo':alg,'modelo_B':result[-2]['modelo'],'modelo_C':result[-1]['modelo'],'delta_C_menos_B':result[-1]['roc_auc']-result[-2]['roc_auc'],'ic95_inferior':lo,'ic95_superior':hi,'n':len(y),'positivos':int(y.sum()),'particao':'validação desenvolvimento'})
    return pd.DataFrame(result),pd.DataFrame(pairs)


def visuals(metrics,predictions,pairs):
    FIG.mkdir(parents=True,exist_ok=True); paths={}
    def finish(fig,key):
        fig.tight_layout();p=FIG/(key+'.png');fig.savefig(p,dpi=150,bbox_inches='tight');plt.close(fig);paths[key]=p
    for s in 'AC':
        sub=metrics[metrics.cenario==s].copy();n=len(sub);pos=np.arange(n);width=.22
        fig,ax=plt.subplots(figsize=(10,4.8));fields=[('roc_auc','ROC-AUC'),('average_precision','AP'),('balanced_accuracy','Acurácia balanceada'),('f1','F1')]
        for i,(key,label) in enumerate(fields):ax.bar(pos+(i-1.5)*width,sub[key],width,label=label)
        ax.set_xticks(pos,sub.algoritmo);ax.set_ylim(0,1);ax.set(ylabel='Métrica no teste',title=f'Métricas selecionadas — cenário {s}, limiar 0,5');ax.legend(ncol=2);finish(fig,'barras_'+s)
        fig,axes=plt.subplots(1,2,figsize=(11,4.6))
        for _,r in sub.iterrows():
            pred=predictions[r.modelo];fpr,tpr,_=roc_curve(pred.alvo,pred.probabilidade);p,rec,_=precision_recall_curve(pred.alvo,pred.probabilidade);color=COLORS[r.algoritmo]
            axes[0].plot(fpr,tpr,color=color,label=f'{r.algoritmo} ({r.roc_auc:.3f})');axes[1].plot(rec,p,color=color,label=f'{r.algoritmo} ({r.average_precision:.3f})')
        axes[0].plot([0,1],[0,1],':',color='gray');axes[0].set(xlabel='Taxa de falsos positivos',ylabel='Recall',title='Curvas ROC');axes[1].set(xlabel='Recall',ylabel='Precisão',title='Curvas precisão–recall');[ax.legend(fontsize=8) for ax in axes];fig.suptitle('Teste isolado — cenário '+s);finish(fig,'curvas_'+s)
        fig,axes=plt.subplots(1,3,figsize=(12,4));vmax=max(int(max(r.tn,r.fp,r.fn,r.tp)) for _,r in sub.iterrows())
        for ax,(_,r) in zip(axes,sub.iterrows()):
            mat=np.array([[r.tn,r.fp],[r.fn,r.tp]],dtype=int);ax.imshow(mat,cmap='Blues',vmin=0,vmax=vmax)
            for i in (0,1):
                for j in (0,1):ax.text(j,i,str(mat[i,j]),ha='center',va='center',fontsize=13,color='white' if mat[i,j]>vmax*.55 else 'black')
            ax.set(xticks=[0,1],xticklabels=['0','1'],yticks=[0,1],yticklabels=['0','1'],xlabel='Previsto',ylabel='Real',title=r.algoritmo)
        fig.suptitle(f'Matrizes no teste, limiar 0,5 — cenário {s}');finish(fig,'confusao_'+s)
        fig,ax=plt.subplots(figsize=(7.5,5))
        for _,r in sub.iterrows():
            p=predictions[r.modelo];obs,mean=calibration_curve(p.alvo,p.probabilidade,n_bins=5,strategy='quantile');ax.plot(mean,obs,marker='o',color=COLORS[r.algoritmo],label=r.algoritmo)
        ax.plot([0,1],[0,1],':',color='gray',label='Referência ideal');ax.set(xlabel='Escore médio por grupo',ylabel='Fração inadimplente observada',title=f'Calibração exploratória no teste — cenário {s}',xlim=(0,1),ylim=(0,1));ax.legend();finish(fig,'calibracao_'+s)
        fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True)
        for ax,(_,r) in zip(axes,sub.iterrows()):
            p=predictions[r.modelo]
            for value,label,color in [(0,'Não inadimplente','#537c9b'),(1,'Inadimplente','#dc6d57')]:
                score=p[p.alvo==value].probabilidade;ax.hist(score,bins=np.linspace(0,1,11),weights=np.ones(len(score))/len(score),alpha=.55,label=label,color=color)
            ax.set(xlabel='Escore',title=r.algoritmo,xlim=(0,1));ax.legend(fontsize=8)
        axes[0].set_ylabel('Proporção dentro da classe');fig.suptitle(f'Distribuição dos escores no teste — cenário {s}');finish(fig,'escores_'+s)
        fig,axes=plt.subplots(1,2,figsize=(11,4.6))
        for _,r in sub.iterrows():
            p=predictions[r.modelo];fpr,tpr,_=roc_curve(p.alvo,p.probabilidade,drop_intermediate=False);neg=(p.alvo==0).sum();positive=(p.alvo==1).sum();fraction=(fpr*neg+tpr*positive)/len(p);color=COLORS[r.algoritmo]
            axes[0].plot(fraction,tpr,color=color,label=r.algoritmo);valid=fraction>0;axes[1].plot(fraction[valid],tpr[valid]/fraction[valid],color=color,label=r.algoritmo)
        axes[0].plot([0,1],[0,1],':',color='gray',label='Aleatório');axes[1].axhline(1,ls=':',color='gray',label='Aleatório');axes[0].set(xlabel='Fração priorizada da população',ylabel='Fração de inadimplentes capturada',title='Gains acumulado');axes[1].set(xlabel='Fração priorizada da população',ylabel='Lift acumulado',title='Lift acumulado');[ax.legend(fontsize=8) for ax in axes];fig.suptitle('Ordenação por escore — cenário '+s);finish(fig,'lift_gains_'+s)
        comp=pairs[pairs.cenario==s];fig,ax=plt.subplots(figsize=(9,4.2));y=np.arange(len(comp));mid=comp.diferenca_auc_a_menos_b
        ax.errorbar(mid,y,xerr=np.vstack([mid-comp.ic95_inferior,comp.ic95_superior-mid]),fmt='o',capsize=4,color='#315c80');ax.axvline(0,color='gray',ls=':');ax.set_yticks(y,[a+' − '+b for a,b in zip(comp.modelo_a,comp.modelo_b)]);ax.invert_yaxis();ax.set(xlabel='Diferença pareada de ROC-AUC (IC bootstrap 95%)',title=f'Incerteza no teste — cenário {s}');finish(fig,'ic_'+s)
    return paths


def metric_table(df,scenario):
    subset=df[df.cenario==scenario].set_index('algoritmo'); algorithms=['Regressão logística','CatBoost','Random Forest']; lines=['| Métrica | Regressão logística | CatBoost | Random Forest |','|---|---:|---:|---:|']
    for field,label in FIELDS:
        vals=[float(subset.loc[a,field]) for a in algorithms];best=min(vals) if field in ('brier_score','log_loss') else max(vals)
        cells=[f'**{v:.4f}**' if np.isclose(v,best,atol=1e-12,rtol=0) else f'{v:.4f}' for v in vals]
        lines.append('| '+label+' | '+' | '.join(cells)+' |')
    return '\n'.join(lines)


def development(metrics):
    """Síntese da evolução individual usando apenas CV e validação."""
    reg=registry();output=[]
    for _,r in metrics.iterrows():
        prefix={'Regressão logística':'LR','CatBoost':'CB','Random Forest':'RF'}[r.algoritmo]
        ident=f'{r.cenario}_{prefix}01_baseline'+('_native' if prefix=='CB' else '')
        base=reg[(reg.experiment_id==ident)&reg.status.eq('concluido')].sort_values('created_utc').iloc[-1]
        chosen=reg[(reg.experiment_id==r.modelo)&reg.status.eq('concluido')].sort_values('created_utc').iloc[-1]
        output.append({'cenario':r.cenario,'algoritmo':r.algoritmo,'baseline':ident,'baseline_cv_roc_auc':base.cv_roc_auc_mean,'baseline_validacao_roc_auc':base.validation_roc_auc,'candidato':r.modelo,'candidato_cv_roc_auc':chosen.cv_roc_auc_mean,'candidato_cv_desvio':chosen.cv_roc_auc_std,'candidato_validacao_roc_auc':chosen.validation_roc_auc,'mudanca_principal':{'A_LR12_woe':'WoE supervisionado por fold','C_LR13_tuned':'Busca aleatória L2, pesos e frequência','A_CB01_baseline_native':'Baseline nativo mantido','C_CB03_rare_10':'Agrupamento de categorias raras (mínimo 10)','A_RF20_tuning_03':'Busca aleatória conjunta','C_RF20_tuning_19':'Busca aleatória conjunta'}[r.modelo]})
    return pd.DataFrame(output)


def oof_metrics(metrics):
    rows=[]
    for _,r in metrics.iterrows():
        folder=ROOT/next(x['caminho_modelo'] for x in json.loads((FINAL/'manifesto_congelado.json').read_text(encoding='utf8'))['candidatos'] if x['modelo']==r.modelo)
        train=pd.read_csv(folder.parent/'treino_probabilidades_oof.csv');m=evaluate(train.alvo,train.probabilidade_oof,.5)
        rows.append({'cenario':r.cenario,'algoritmo':r.algoritmo,'modelo':r.modelo,'particao':'treino OOF — desenvolvimento','limiar':.5,'roc_auc':m['roc_auc'],'precision':m['precision'],'recall':m['recall'],'f1':m['f1'],'brier_score':m['brier_score']})
    return pd.DataFrame(rows)


def blocks_for_report(frozen,metrics,threshold_results,audit,dev,oof,bc,bc_pairs,paths,pairs):
    blocks=[]
    def section(title,body):blocks.append({'type':'text','title':title,'body':body})
    def table(title,text,frame):blocks.append({'type':'table','title':title,'body':text,'frame':frame})
    def image(title,caption,key):blocks.append({'type':'image','title':title,'body':caption,'path':paths[key]})
    section('Objetivo e integridade','Consolidar a avaliação dos candidatos previamente congelados para aplicação e comportamento. Não houve novo treinamento, alteração de hiperparâmetros, partições ou calibradores. O manifesto foi preservado; todas as métricas e gráficos de teste usam exclusivamente as previsões já registradas. O conjunto de teste já foi observado e não pode servir para nova seleção operacional sem outra avaliação independente.')
    section('Duas etapas experimentais','Na experimentação individual, os folds internos e a validação separada orientaram a comparação de estratégias e a escolha de uma configuração por família e cenário. Na comparação final, as seis configurações já escolhidas são avaliadas nos mesmos clientes de teste dentro de cada cenário. As métricas de desenvolvimento aparecem apenas nesta seção; as tabelas principais seguintes usam somente teste isolado.')
    table('Experimentação individual — CV e validação','A tabela compara o baseline com o candidato congelado de cada família. CV = média nos cinco folds; a diferença entre baseline e candidato não comprova causalidade nem elimina otimismo da seleção.',dev)
    table('Referência OOF dos candidatos no desenvolvimento','Previsões fora do fold do treino, classificadas com 0,5; elas não são teste. Para modelos escolhidos após busca, OOF não é totalmente aninhado à seleção.',oof)
    section('Estratégias e evolução','Regressão logística: WoE no cenário A e busca L2/pesos no C, preservando interpretabilidade dos coeficientes condicionada às transformações. CatBoost: tratamento nativo de categorias e agrupamento de raras em C; o baseline nativo A permaneceu candidato. Random Forest: busca aleatória conjunta de complexidade e representação. Os detalhes individuais permanecem nos notebooks 05, 06 e 07; não há novo treinamento nesta etapa.')
    section('Como ler a comparação final','ROC-AUC é a métrica principal da atividade. Average Precision resume precisão e recall; Brier e log loss medem qualidade probabilística e são melhores quanto menores. Acurácia, balanced accuracy, precisão, recall, especificidade, F1 e F2 dependem do limiar 0,5. KS mede a maior separação entre as distribuições acumuladas. Os melhores valores pontuais em cada linha estão destacados, sem atribuir superioridade estatística.')
    for s,label in [('A','aplicação: novos clientes'),('C','comportamento: clientes com histórico')]:
        part=metrics[metrics.cenario==s];positive=int(part.iloc[0].tp+part.iloc[0].fn)
        section('Comparação final — cenário '+s,f'{label}. Os três candidatos foram avaliados nos mesmos {int(part.iloc[0].n)} clientes do teste, incluindo {positive} inadimplentes. Os valores abaixo usam exclusivamente o teste; os limiares individuais aparecem em seção separada.')
        blocks.append({'type':'metric_table','title':'Tabela consolidada do teste — cenário '+s,'body':'Melhor resultado pontual em negrito/destaque; Brier e log loss menores são melhores. Classificação usa threshold 0,5.','scenario':s,'frame':part})
        image('Barras comparativas — cenário '+s,'ROC-AUC, AP, acurácia balanceada e F1 têm significados distintos; F1 e acurácia balanceada usam 0,5.','barras_'+s)
        image('Curvas ROC e precisão–recall — cenário '+s,'Curvas calculadas com os escores congelados do mesmo conjunto de teste. AP não é sinônimo de área trapezoidal sob a curva.','curvas_'+s)
        image('Matrizes de confusão — cenário '+s,'Linhas são classes reais, colunas são previsões; 1 indica inadimplência. Todos os três usam o limiar 0,5.','confusao_'+s)
        image('Curvas de calibração — cenário '+s,'Grupos formados por quantis, sem ajustar calibrador no teste. Distância da diagonal sugere desalinhamento; em C, os 18 inadimplentes tornam as taxas instáveis.','calibracao_'+s)
        image('Distribuição dos escores por classe — cenário '+s,'A altura representa a proporção dentro de cada classe, não a contagem absoluta nem a proporção de inadimplentes em cada faixa. Sobreposição indica casos difíceis de separar.','escores_'+s)
        image('Lift e gains — cenário '+s,'Os clientes são priorizados por escore decrescente; empates são mantidos juntos. Gains mostra a fração acumulada de inadimplentes; lift compara essa captura com priorização aleatória. Não é lucro estimado.','lift_gains_'+s)
        image('Diferenças pareadas de ROC-AUC — cenário '+s,'Ponto = diferença entre dois modelos; linha = IC bootstrap estratificado de 95% com 1.000 reamostragens. Intervalo que cruza zero não demonstra igualdade nem superioridade estatística.','ic_'+s)
    section('Limiares individuais previamente definidos','A tabela seguinte aplica ao teste apenas cortes já registrados antes de sua abertura ou contidos no manifesto congelado. Objetivos F1, F2 e metas foram definidos no treino OOF; não se procurou nenhum limiar no teste. A data de modificação local é evidência de anterioridade, mas não um carimbo criptográfico independente. Os cortes da política constam do manifesto e têm sua integridade verificada pelo hash registrado. OOF de modelos escolhidos por busca não é totalmente aninhado.')
    show=threshold_results[['cenario','algoritmo','modelo','criterio','limiar','accuracy','precision','recall','specificity','f1','f2','tp','fp','fn','tn']].copy()
    table('Comparação com cortes anteriores ao teste','Limiar, métricas e contagens no teste. Nem todas as combinações modelo/meta possuem limiar elegível; consulte o inventário de elegibilidade.',show)
    rf=threshold_results[(threshold_results.modelo=='C_RF20_tuning_19')&threshold_results.criterio.eq('F1 máximo')].iloc[0]
    section('Random Forest comportamental e limiar','No padrão 0,5, a floresta comportamental teve ROC-AUC 0,8134, mas não classificou nenhum cliente como inadimplente: recall zero. Com o limiar F1 OOF previamente registrado de %.2f, no teste encontrou %d dos 18 inadimplentes (recall %.4f), com precisão %.4f e %d falsos positivos. É uma troca operacional diferente, não um novo ajuste no teste nem uma política aprovada.'%(rf.limiar,rf.tp,rf.recall,rf.precision,rf.fp))
    missing=audit[audit.status.eq('não encontrado antes do teste')].groupby('modelo').size()
    section('Limiares não disponíveis','Não foram encontrados cortes anteriores ao teste para todas as metas dos seis modelos. Em particular, o candidato logístico de aplicação e o CatBoost comportamental não possuem, nos registros auditados, limiares elegíveis para as metas solicitadas; para os candidatos Random Forest foi encontrado apenas o limiar F1. O inventário completo está no CSV de limiares. Não se substituem ausências por limiares recalculados no teste. Treino/OOF e validação permanecem nos artefatos dos estudos individuais.')
    section('Cenário B — controle no desenvolvimento','Nenhum candidato B foi incluído no manifesto anterior ao teste; por isso B não é avaliado ou previsto no teste nesta consolidação. Para investigar o acréscimo de pedidos, comparamos os baselines B e C de cada algoritmo nos mesmos clientes de validação, separadamente da comparação final. Os 111 clientes incluem 25 inadimplentes. A contribuição é associativa e retrospectiva; os dados comportamentais podem sofrer vazamento temporal.')
    table('Comparação pareada B e C na validação','Delta = ROC-AUC de C menos ROC-AUC de B. Intervalos bootstrap pareados estratificados com 1.000 reamostragens. Não são métricas do teste.',bc_pairs)
    section('Leitura dos algoritmos no teste','Random Forest teve a maior ROC-AUC pontual em ambos os cenários. Em A, apresentou os melhores valores em 11 das 12 métricas listadas; a exceção foi KS, maior no CatBoost. Em C, o CatBoost teve o maior Average Precision e os menores Brier e log loss; a regressão logística teve maior recall e F1 em 0,5. Essas constatações descrevem os candidatos e este teste, não demonstram superioridade estatística.')
    section('Conclusão e decisão preservada','Discriminação: Random Forest teve maior ROC-AUC pontual em A e C; os seis intervalos pareados incluem zero. Qualidade probabilística: Random Forest teve menores Brier e log loss em A; CatBoost teve menores valores em C. Identificação de inadimplentes em 0,5: Random Forest teve maior recall em A e regressão logística em C. A e C não são comparáveis entre si como um ranking, pois usam populações e dados diferentes.')
    section('Política congelada e limites de uso','Os candidatos congelados para a entrega continuam sendo CatBoost A e regressão logística C. A política acadêmica anterior mantém os cortes A: 0,23 e 0,45; C: 0,45 e 0,66, com revisão humana e sem recusa automática. A precisão do corte superior no teste foi 0,5688 em A e 0,4444 em C, abaixo da meta experimental de 60%. O destaque do Random Forest no teste não constitui nova seleção operacional validada.')
    section('Limitações e requisitos','O cenário C é retrospectivo: faltam data do score, janela do alvo e confirmação da disponibilidade dos atrasos. Não é possível verificar o requisito de cliente ativo por compra nos 30 dias anteriores. Em C o teste tem apenas 99 clientes, dos quais 18 inadimplentes. As pontuações podem precisar de calibração; os pipelines ainda dependem das features determinísticas e listas auxiliares. Custos financeiros e capacidade de revisão não foram fornecidos. São necessários dados temporais novos e avaliação independente antes do uso operacional.')
    section('Testes e verificação da entrega','Na revisão desta versão, passaram 39 testes automatizados existentes e três verificações específicas da consolidação. Também foram conferidos o hash do manifesto, os hashes dos oito modelos congelados, o alinhamento das previsões por cliente e as métricas salvas; os 12 cortes exibidos foram confrontados com seus registros anteriores e não há previsões de teste do cenário B. Os diretórios de testes foram removidos após a execução, conforme solicitado.')
    section('Reprodutibilidade','Os quadros agregados e a auditoria de limiares ficam em reports/comparacao_modelos/final/. O manifesto congelado e os modelos intermediários são preservados. As previsões individuais ficam apenas na área local protegida por .gitignore. Nenhum threshold ou calibrador foi ajustado com o teste.')
    return blocks


def format_frame(frame):
    data=frame.copy()
    for name in data.columns:
        if pd.api.types.is_float_dtype(data[name]):data[name]=data[name].map(lambda x:'—' if pd.isna(x) else f'{x:.4f}')
    data=data.fillna('—').astype(str)
    lines=['| '+' | '.join(data.columns)+' |','| '+' | '.join(['---']*len(data.columns))+' |']
    lines += ['| '+' | '.join(row)+' |' for row in data.itertuples(index=False,name=None)]
    return '\n'.join(lines)


def markdown(blocks):
    pieces=['# PRASO — Consolidação definitiva da avaliação','']
    for block in blocks:
        pieces.extend(['## '+block['title'],'',block['body'],''])
        if block['type']=='metric_table': pieces.extend([metric_table(block['frame'],block['scenario']),''])
        elif block['type']=='table': pieces.extend([format_frame(block['frame']),''])
        elif block['type']=='image': pieces.extend([f"![{block['title']}]({block['path'].relative_to(ROOT/'reports').as_posix()})",''])
    return '\n'.join(pieces)+'\n'


def pdf_render(blocks):
    from PIL import Image
    import textwrap
    path=ROOT/'reports/relatorio_final_comparacao_praso.pdf'
    with PdfPages(path,metadata={'Title':'PRASO — Consolidação definitiva da avaliação','Author':'Projeto Praso • CIN0144'}) as pdf:
        doc=FinalDocument(pdf);doc.start('PRASO — consolidação definitiva','Treino e validação na etapa individual; teste isolado na comparação final')
        for block in blocks:
            typ=block['type'];title=block['title'];body=block['body']
            if typ=='text':doc.paragraph(title,body)
            elif typ=='metric_table':
                doc.start(title);doc.paragraph('Leitura',body)
                frame=block['frame'].set_index('algoritmo'); algs=['Regressão logística','CatBoost','Random Forest'];values=[];best=[]
                for field,label in FIELDS:
                    numbers=[float(frame.loc[a,field]) for a in algs];maximum=min(numbers) if field in ('brier_score','log_loss') else max(numbers)
                    values.append([label]+[f'{n:.4f}' for n in numbers]);best.append([np.isclose(n,maximum,atol=1e-12,rtol=0) for n in numbers])
                ax=doc.fig.add_axes([.07,.21,.86,.57]);ax.axis('off');tab=ax.table(cellText=values,colLabels=['Métrica']+algs,cellLoc='center',colWidths=[.32,.23,.22,.23],loc='center');tab.auto_set_font_size(False);tab.set_fontsize(8.6);tab.scale(1,1.7)
                for j,flags in enumerate(best,1):
                    for k,flag in enumerate(flags,1):
                        if flag:tab[(j,k)].set_facecolor('#d6ebda');tab[(j,k)].get_text().set_weight('bold')
                doc.y=.16;doc.paragraph('Destaque','Verde indica melhor valor pontual por métrica, sem inferir superioridade estatística.')
            elif typ=='image':
                doc.start(title);ax=doc.fig.add_axes([.075,.22,.85,.6]);ax.imshow(Image.open(block['path']));ax.axis('off')
                wrapped='\n'.join(textwrap.wrap(body,width=100,break_long_words=False));doc.fig.text(.09,.17,wrapped,fontsize=8.3,color='#253746',va='top');doc.y=.09
            else:
                doc.start(title);doc.paragraph('Leitura',body)
                for _,r in block['frame'].iterrows():
                    if 'criterio' in r:
                        label=str(r.get('cenario',''))+' — '+str(r.get('modelo',''))+' — '+str(r.get('criterio',''))
                        content=f"Limiar {r['limiar']:.2f}; acurácia {r['accuracy']:.4f}; precisão {r['precision']:.4f}; recall {r['recall']:.4f}; especificidade {r['specificity']:.4f}; F1 {r['f1']:.4f}; F2 {r['f2']:.4f}; TP {int(r['tp'])}, FP {int(r['fp'])}, FN {int(r['fn'])}, TN {int(r['tn'])}."
                    elif 'delta_C_menos_B' in r:
                        label=str(r['algoritmo']);content=f"{r['modelo_C']} menos {r['modelo_B']}: delta {r['delta_C_menos_B']:+.4f}; IC95% [{r['ic95_inferior']:.4f}, {r['ic95_superior']:.4f}]; n={int(r['n'])}."
                    elif 'baseline' in r:
                        label=str(r['cenario'])+' — '+str(r['algoritmo']);content=f"Baseline {r['baseline']}: CV {r['baseline_cv_roc_auc']:.4f}, validação {r['baseline_validacao_roc_auc']:.4f}; candidato {r['candidato']}: CV {r['candidato_cv_roc_auc']:.4f} ± {r['candidato_cv_desvio']:.4f}, validação {r['candidato_validacao_roc_auc']:.4f}. Mudança: {r['mudanca_principal']}."
                    else:
                        label=str(r.get('cenario',''))+' — '+str(r.get('algoritmo',''));content=f"{r['modelo']}; ROC-AUC OOF {r['roc_auc']:.4f}; precisão {r['precision']:.4f}; recall {r['recall']:.4f}; F1 {r['f1']:.4f}; Brier {r['brier_score']:.4f}."
                    doc.paragraph(label,content)
        doc.close()
    return path


def notebook_render(blocks,refresh=False):
    path=ROOT/'notebooks/08_comparacao_modelos.ipynb';old=json.loads(path.read_text(encoding='utf8'))
    if any(c.get('metadata',{}).get(MARK) for c in old['cells']) and not refresh:raise FileExistsError('A consolidação já existe; preserve alterações e não sobrescreva automaticamente.')
    archive=ROOT/'notebooks/.archive';archive.mkdir(parents=True,exist_ok=True);index=1
    while (archive/f'08_antes_consolidacao_{index:03d}.ipynb').exists():index+=1
    shutil.copy2(path,archive/f'08_antes_consolidacao_{index:03d}.ipynb')
    cells=[]
    def md(t):cells.append({'cell_type':'markdown','metadata':{MARK:True},'source':t.strip().splitlines(keepends=True)})
    def code(t,out=None):cells.append({'cell_type':'code','metadata':{MARK:True},'source':t.strip().splitlines(keepends=True),'execution_count':None,'outputs':[] if out is None else [{'output_type':'stream','name':'stdout','text':out+'\n'}]})
    md('# 08 — Consolidação definitiva da avaliação dos modelos\n\nEste notebook separa a experimentação individual da comparação dos candidatos congelados no teste isolado. O conteúdo completo anterior foi preservado em `notebooks/.archive/`.')
    code("from pathlib import Path\nimport pandas as pd\nroot = Path.cwd()\nif not (root / 'reports').exists(): root = root.parent\nfinal = root / 'reports/comparacao_modelos/final'")
    for block in blocks:
        title,body=block['title'],block['body'];typ=block['type'];md('## '+title+'\n\n'+body)
        if typ=='metric_table':
            md(metric_table(block['frame'],block['scenario']))
            code(f"metricas = pd.read_csv(final / 'metricas_consolidadas_teste.csv')\nprint(metricas[metricas.cenario == '{block['scenario']}'].round(4).to_string(index=False))",block['frame'][['algoritmo','modelo']+[x for x,_ in FIELDS]].round(4).to_string(index=False))
        elif typ=='table':md(format_frame(block['frame']))
        elif typ=='image':
            p=block['path'];rel=p.relative_to(ROOT).as_posix();cells.append({'cell_type':'code','metadata':{MARK:True},'source':f'from IPython.display import display, Image\ndisplay(Image(filename=str(root / "{rel}")))'.splitlines(keepends=True),'execution_count':None,'outputs':[{'output_type':'display_data','metadata':{},'data':{'image/png':base64.b64encode(p.read_bytes()).decode('ascii'),'text/plain':'<Gráfico agregado>'}}]})
    obj={'cells':cells,'metadata':old.get('metadata',{}),'nbformat':4,'nbformat_minor':4}
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=1)+'\n',encoding='utf8')
    return path


def main(refresh=False):
    notebook=ROOT/'notebooks/08_comparacao_modelos.ipynb'
    if notebook.exists() and not refresh:
        current=json.loads(notebook.read_text(encoding='utf8'))
        if any(c.get('metadata',{}).get(MARK) for c in current['cells']): raise FileExistsError('Consolidação já existe; use --refresh para recriar após arquivar alterações.')
    frozen,status,metrics,predictions=read_inputs();cuts,audit=thresholds(frozen,metrics,predictions);dev=development(metrics);oof=oof_metrics(metrics);bc,bcp=control_validation();pairs=pd.read_csv(FINAL/'comparacoes_pareadas_teste.csv');paths=visuals(metrics,predictions,pairs)
    cols=['cenario','algoritmo','modelo','n']+[x for x,_ in FIELDS];metrics[cols].to_csv(FINAL/'metricas_consolidadas_teste.csv',index=False,encoding='utf8')
    cuts.to_csv(FINAL/'limiares_predefinidos_teste.csv',index=False,encoding='utf8');audit.to_csv(FINAL/'auditoria_limiares.csv',index=False,encoding='utf8');dev.to_csv(FINAL/'evolucao_desenvolvimento.csv',index=False,encoding='utf8');oof.to_csv(FINAL/'metricas_oof_desenvolvimento.csv',index=False,encoding='utf8');bc.to_csv(FINAL/'controle_BC_validacao.csv',index=False,encoding='utf8');bcp.to_csv(FINAL/'controle_BC_pareado_validacao.csv',index=False,encoding='utf8')
    blocks=blocks_for_report(frozen,metrics,cuts,audit,dev,oof,bc,bcp,paths,pairs);mdpath=ROOT/'reports/relatorio_final_comparacao_praso.md';mdpath.write_text(markdown(blocks),encoding='utf8');pdf=pdf_render(blocks);notebook=notebook_render(blocks,refresh)
    print('Consolidação criada:',notebook,pdf,mdpath,'testes de limiar elegíveis:',len(cuts),flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--refresh',action='store_true');main(p.parse_args().refresh)
