"""Consolida validação, calibração e limiares sem acessar dados de teste."""
import json
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.model_selection import StratifiedKFold
from sklearn import metrics as m
from .data_preparation import load_scenarios
from .evaluation import evaluate
from .experiment_tracker import registry, MODELS
from src.data_loader import ROOT


def choose(g):
    # Configuração com aviso de não convergência não concorre à seleção.
    g=g[(g.algorithm=='LogisticRegression') & ~g.experiment_id.str.contains('elastic',case=False,na=False)]
    shortlist=g[g.validation_roc_auc >= g.validation_roc_auc.max() - .02]
    shortlist=shortlist[shortlist.cv_roc_auc_mean >= shortlist.cv_roc_auc_mean.max() - .01]
    return shortlist.sort_values(['validation_roc_auc','cv_roc_auc_std'],ascending=[False,True]).iloc[0]


def version_dir(base):
    base.mkdir(parents=True,exist_ok=True); i=1
    while (base/f'run_{i:03d}').exists(): i+=1
    p=base/f'run_{i:03d}'; p.mkdir(); return p


def main():
    data, hashes=load_scenarios(); reg=registry(); reg=reg[reg.status=='concluido'].copy()
    report=ROOT/'reports/experiments/logistic_regression'; report.mkdir(parents=True,exist_ok=True)
    champions={}; metrics_all={}
    for s in 'ABC':
        rows=reg[reg.scenario==s]; best=choose(rows); baseline=rows[rows.experiment_id==f'{s}_LR01_baseline'].iloc[-1]
        model=joblib.load(best.model_path); folder=Path(best.model_path).parent
        oof=pd.read_csv(folder/'treino_probabilidades_oof.csv'); val=pd.read_csv(folder/'validacao_probabilidades.csv')
        thresholds=np.arange(.05,.951,.05); grid=pd.DataFrame([evaluate(oof.alvo,oof.probabilidade_oof,float(t)) for t in thresholds])
        choices={'f1':float(grid.loc[grid.f1.idxmax(),'threshold']), 'f2':float(grid.loc[grid.f2.idxmax(),'threshold']), 'balanced_accuracy':float(grid.loc[grid.balanced_accuracy.idxmax(),'threshold']), 'youden':float(grid.loc[(grid.recall+grid.specificity-1).idxmax(),'threshold'])}
        achievable=grid[grid.recall>=.8]; choices['recall_80'] = float(achievable.threshold.max()) if len(achievable) else None
        threshold_metrics={k:evaluate(val.alvo,val.probabilidade,v) for k,v in choices.items() if v is not None}
        path=version_dir(report/'thresholds'/s)
        grid.to_csv(path/'treino_oof_limites.csv',index=False)
        (path/'limiares_validacao.json').write_text(json.dumps({'limiares_oof':choices,'metricas_validacao':threshold_metrics,'modelo':best.experiment_id,'alerta':'OOF após seleção de hiperparâmetros não é avaliação aninhada; teste reservado.'},ensure_ascii=False,indent=2),encoding='utf-8')
        figdir=ROOT/'reports/figures/logistic_regression'/s; figdir.mkdir(parents=True,exist_ok=True)
        fig,ax=plt.subplots(figsize=(8,5)); ax.plot(grid.threshold,grid.precision,label='Precisão'); ax.plot(grid.threshold,grid.recall,label='Recall'); ax.plot(grid.threshold,grid.f1,label='F1'); ax.plot(grid.threshold,grid.f2,label='F2'); ax.plot(grid.threshold,grid.specificity,label='Especificidade'); ax.set(xlabel='Limiar',ylabel='Métrica no treino OOF',title=f'Trade-offs por limiar — cenário {s}'); ax.legend(); fig.tight_layout(); fig.savefig(figdir/'limiares.png',dpi=130); plt.close(fig)
        # Calibração usa apenas treino, e suas métricas são calculadas na validação externa.
        calibration=[]; tr=data[s]['treino']; ext=data[s]['validacao']
        for method in ('sigmoid','isotonic'):
            calibrator=CalibratedClassifierCV(estimator=clone(model),method=method,cv=StratifiedKFold(5,shuffle=True,random_state=42))
            start=time.perf_counter(); calibrator.fit(tr['X'],tr['y']); p=calibrator.predict_proba(ext['X'])[:,1]; scores=evaluate(ext['y'],p)
            dest=version_dir(MODELS/'calibracao'/s/(str(best.experiment_id)+'_'+method))
            joblib.dump(calibrator,dest/'pipeline.joblib')
            info={'cenario':s,'metodo':method,'origem':str(best.model_path),'hashes':hashes,'metricas_validacao':scores,'tempo_segundos':time.perf_counter()-start,'nota':'Calibração por folds no treino; nenhum dado de teste.'}
            (dest/'metadata.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
            pd.DataFrame({'id_cliente':ext['ids'],'alvo':ext['y'],'probabilidade':p}).to_csv(dest/'validacao_probabilidades.csv',index=False)
            calibration.append({'method':method,'brier':scores['brier_score'],'log_loss':scores['log_loss'],'roc_auc':scores['roc_auc'],'average_precision':scores['average_precision'],'path':str(dest/'pipeline.joblib')})
        pd.DataFrame(calibration).to_csv(path/'calibracao_validacao.csv',index=False)
        champions[s]={'id':str(best.experiment_id),'modelo':str(best.model_path),'cv_roc_auc':float(best.cv_roc_auc_mean),'cv_std':float(best.cv_roc_auc_std),'validacao_roc_auc':float(best.validation_roc_auc),'baseline':str(baseline.model_path),'motivo':'Entre candidatos em até 0,02 da maior ROC-AUC de validação, considerar os que estão em até 0,01 da maior média CV; escolher a maior validação entre estes. Diferenças e seleção múltipla continuam incertas.','limiares':choices,'calibracao':calibration}
        metrics_all[s]={'baseline':json.loads((Path(baseline.model_path).parent/'metrics.json').read_text(encoding='utf-8'))['validacao'],'campeao':json.loads((folder/'metrics.json').read_text(encoding='utf-8'))['validacao']}
        # Visualizações de validação: sem uso do conjunto de teste.
        fig,ax=plt.subplots(figsize=(7,5))
        for label,row in [('Baseline',baseline),('Candidato',best)]:
            d=pd.read_csv(Path(row.model_path).parent/'validacao_probabilidades.csv'); fpr,tpr,_=m.roc_curve(d.alvo,d.probabilidade); ax.plot(fpr,tpr,label=f'{label}: AUC={m.roc_auc_score(d.alvo,d.probabilidade):.3f}')
        ax.plot([0,1],[0,1],'--',color='gray'); ax.set(xlabel='Taxa de falsos positivos',ylabel='Recall',title=f'Curvas ROC — validação {s}'); ax.legend(); fig.tight_layout(); fig.savefig(figdir/'roc_validacao.png',dpi=130); plt.close(fig)
        fig,ax=plt.subplots(figsize=(7,5)); x,y=calibration_curve(val.alvo,val.probabilidade,n_bins=8,strategy='quantile'); ax.plot(y,x,marker='o',label='Sem calibração')
        for info in calibration:
            d=pd.read_csv(Path(info['path']).parent/'validacao_probabilidades.csv'); x,y=calibration_curve(d.alvo,d.probabilidade,n_bins=8,strategy='quantile'); ax.plot(y,x,marker='o',label=info['method'])
        ax.plot([0,1],[0,1],'--',color='gray'); ax.set(xlabel='Probabilidade média',ylabel='Frequência observada',title=f'Calibração — validação {s}'); ax.legend(); fig.tight_layout(); fig.savefig(figdir/'calibracao.png',dpi=130); plt.close(fig)
        print('CONSOLIDADO',s,str(best.experiment_id), 'AUC',round(best.validation_roc_auc,4),flush=True)
    # Avaliação do modelo A, sem retreinar, sobre clientes da validação B.
    A=joblib.load(champions['A']['modelo']); b=data['B']['validacao']; probs=A.predict_proba(b['X'])[:,1]
    transfer=evaluate(b['y'],probs)
    champions['A_sobre_B']={'metricas_validacao':transfer,'n':len(b['y']),'descricao':'Modelo de aplicação treinado no cenário A, sem retreino, aplicado à validação B.'}
    output=MODELS/'champions'; output.mkdir(parents=True,exist_ok=True)
    # Arquivo de referência é versionado; modelos não são copiados.
    dest=version_dir(output/'logistic_regression')
    (dest/'champions.json').write_text(json.dumps(champions,ensure_ascii=False,indent=2),encoding='utf-8')
    (dest/'baseline_vs_candidato.json').write_text(json.dumps(metrics_all,ensure_ascii=False,indent=2),encoding='utf-8')
    return champions,metrics_all,dest


if __name__=='__main__': main()
