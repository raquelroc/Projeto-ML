"""Gráficos agregados e curvas de aprendizado apenas com treino/validação."""
import json
import warnings
from pathlib import Path
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score, precision_recall_curve, confusion_matrix
from src.data_loader import ROOT
from .data_preparation import load_scenarios
from .experiment_tracker import registry, MODELS

warnings.filterwarnings('ignore',category=FutureWarning)


def save(fig, path):
    fig.tight_layout(); fig.savefig(path,dpi=130,bbox_inches='tight'); plt.close(fig)


def draw(learning=True):
    data,_=load_scenarios(); reg=registry(); reg=reg[reg.status=='concluido']
    cp=sorted((MODELS/'champions'/'logistic_regression').glob('run_*/champions.json'))[-1]
    ch=json.loads(cp.read_text(encoding='utf-8'))
    for s in 'ABC':
        dest=ROOT/'reports/figures/logistic_regression'/s; dest.mkdir(parents=True,exist_ok=True)
        subset=reg[(reg.scenario==s)&(reg.algorithm=='LogisticRegression')].sort_values('validation_roc_auc')
        fig,ax=plt.subplots(figsize=(10,max(5,len(subset)*.28))); ax.barh(subset.experiment_id,subset.validation_roc_auc,color='#4c72b0'); ax.errorbar(subset.cv_roc_auc_mean,np.arange(len(subset)),xerr=subset.cv_roc_auc_std,fmt='o',color='#c44e52',label='CV: média ± desvio'); ax.set(xlabel='ROC-AUC',title=f'Experimentos — cenário {s}'); ax.legend(); save(fig,dest/'experimentos_roc.png')
        fig,ax=plt.subplots(figsize=(10,max(5,len(subset)*.28))); ax.barh(subset.experiment_id,subset.validation_average_precision,color='#4c72b0'); ax.set(xlabel='Average Precision na validação',title=f'Precisão média — cenário {s}'); save(fig,dest/'experimentos_average_precision.png')
        fig,ax=plt.subplots(figsize=(10,max(5,len(subset)*.28))); y=np.arange(len(subset)); ax.scatter(subset.train_roc_auc,y,label='Treino',color='#4c72b0'); ax.scatter(subset.validation_roc_auc,y,label='Validação',color='#c44e52'); ax.set_yticks(y,subset.experiment_id); ax.set(xlabel='ROC-AUC',title=f'Treino e validação — cenário {s}'); ax.legend(); save(fig,dest/'treino_validacao.png')
        regularizacao=subset[subset.experiment_id.str.contains('LR09|LR10|LR11')]
        if len(regularizacao):
            fig,ax=plt.subplots(figsize=(8,max(3,len(regularizacao)*.4))); ax.barh(regularizacao.experiment_id,regularizacao.validation_roc_auc,color='#4c72b0'); ax.set(xlabel='ROC-AUC na validação',title='Configurações de regularização'); save(fig,dest/'regularizacao.png')
        bal=subset[subset.experiment_id.str.contains('LR02|LR03|LR04')]; fig,ax=plt.subplots(figsize=(9,max(4,len(bal)*.4))); y=np.arange(len(bal)); ax.barh(y-.18,bal.validation_precision,height=.35,label='Precisão'); ax.barh(y+.18,bal.validation_recall,height=.35,label='Recall'); ax.set_yticks(y,bal.experiment_id); ax.set(xlabel='Validação',title='Estratégias de balanceamento'); ax.legend(); save(fig,dest/'balanceamento.png')
        fig,ax=plt.subplots(figsize=(7,5))
        for label,path in [('Baseline',ch[s]['baseline']),('Candidato',ch[s]['modelo'])]:
            d=pd.read_csv(Path(path).parent/'validacao_probabilidades.csv'); p,r,_=precision_recall_curve(d.alvo,d.probabilidade); ax.plot(r,p,label=label)
        ax.set(xlabel='Recall',ylabel='Precisão',title=f'Curvas Precisão-Recall — validação {s}'); ax.legend(); save(fig,dest/'precisao_recall.png')
        val=pd.read_csv(Path(ch[s]['modelo']).parent/'validacao_probabilidades.csv');
        fig,ax=plt.subplots(figsize=(8,4)); ax.hist([val.loc[val.alvo==0,'probabilidade'],val.loc[val.alvo==1,'probabilidade']],bins=np.linspace(0,1,21),density=True,label=['Não inadimplente','Inadimplente'],alpha=.65); ax.set(xlabel='Probabilidade prevista',ylabel='Densidade',title=f'Probabilidades por classe — validação {s}'); ax.legend(); save(fig,dest/'probabilidades.png')
        matrix=confusion_matrix(val.alvo,(val.probabilidade>=.5).astype(int)); fig,ax=plt.subplots(figsize=(5,4)); im=ax.imshow(matrix,cmap='Blues');
        for i in range(2):
            for j in range(2): ax.text(j,i,str(matrix[i,j]),ha='center',va='center',color='black')
        ax.set(xticks=[0,1],yticks=[0,1],xlabel='Classe prevista',ylabel='Classe real',title=f'Matriz de confusão — limiar 0,5 — {s}'); fig.colorbar(im,ax=ax); save(fig,dest/'matriz_confusao.png')
        coef=Path(ch[s]['modelo']).parent/'coeficientes.csv'
        if coef.exists():
            df=pd.read_csv(coef).sort_values('coeficiente'); df=pd.concat([df.head(10),df.tail(10)]).drop_duplicates(); fig,ax=plt.subplots(figsize=(10,8)); ax.barh(df.feature,df.coeficiente,color=['#4c72b0' if x<0 else '#c44e52' for x in df.coeficiente]); ax.set(xlabel='Coeficiente',title='Coeficientes do candidato: extremos'); save(fig,dest/'coeficientes.png')
        if learning:
            rows=[]; tr=data[s]['treino']; X,y=tr['X'],tr['y']; cv=StratifiedKFold(5,shuffle=True,random_state=42)
            for label,modelpath in [('baseline',ch[s]['baseline']),('candidato',ch[s]['modelo'])]:
                base=joblib.load(modelpath)
                for fold,(a,b) in enumerate(cv.split(X,y),1):
                    for fraction in [.2,.4,.6,.8,1.0]:
                        indices=a if fraction==1 else train_test_split(a,train_size=fraction,stratify=y.iloc[a],random_state=42)[0]
                        model=clone(base); model.fit(X.iloc[indices],y.iloc[indices]); train_auc=roc_auc_score(y.iloc[indices],model.predict_proba(X.iloc[indices])[:,1]); cv_auc=roc_auc_score(y.iloc[b],model.predict_proba(X.iloc[b])[:,1]); rows.append({'modelo':label,'fold':fold,'fracao':fraction,'n':len(indices),'treino_auc':train_auc,'cv_auc':cv_auc})
                print('CURVA APRENDIZADO',s,label,flush=True)
            lc=pd.DataFrame(rows); lc.to_csv(dest/'curvas_aprendizado.csv',index=False)
            fig,ax=plt.subplots(figsize=(8,5))
            for label,g in lc.groupby('modelo'):
                means=g.groupby('fracao')[['treino_auc','cv_auc']].mean(); ax.plot(means.index,means.cv_auc,marker='o',label=f'{label}: CV'); ax.plot(means.index,means.treino_auc,linestyle='--',label=f'{label}: treino')
            ax.set(xlabel='Fração do treino em cada fold',ylabel='ROC-AUC média',title=f'Curvas de aprendizado — cenário {s}'); ax.legend(); save(fig,dest/'curvas_aprendizado.png')


if __name__=='__main__': draw()
