"""Importância agregada de modelos fixos, exclusivamente em amostra de treino."""
import argparse
import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from src.data_loader import ROOT
from .data_preparation import load_scenarios
from .experiment_tracker import registry


def run(id, sample=200):
    df=registry(); row=df[(df.experiment_id==id)&(df.status=='concluido')&(df.algorithm=='RandomForestClassifier')].iloc[-1]
    data,_=load_scenarios(); train=data[row.scenario]['treino']; model=joblib.load(row.model_path)
    # Amostragem estratificada para preservar as classes; nenhuma validação é usada para selecionar atributos.
    yy=pd.Series(train['y']).reset_index(drop=True); rng=np.random.RandomState(42); indexes=[]
    for value in (0,1):
        ix=np.flatnonzero(yy.to_numpy()==value); count=max(1,round(min(sample,len(yy))*len(ix)/len(yy))); indexes.extend(rng.choice(ix,min(count,len(ix)),replace=False))
    X=train['X'].iloc[indexes]; y=yy.iloc[indexes]
    result=permutation_importance(model,X,y,n_repeats=3,random_state=42,scoring='roc_auc',n_jobs=1)
    perm=pd.DataFrame({'atributo_entrada':X.columns,'importancia_media':result.importances_mean,'desvio':result.importances_std}).sort_values('importancia_media',ascending=False)
    names=model.matrix_.get_feature_names_out(); impurity=pd.DataFrame({'atributo_codificado':names,'importancia':model.model_.feature_importances_}).sort_values('importancia',ascending=False)
    # One-Hot precisa agregar múltiplas colunas ao campo original.
    fields=sorted(model.columns_,key=len,reverse=True)
    def origin(name):
        name=name.split('__',1)[-1]
        return next((f for f in fields if name==f or name.startswith(f+'_')),name)
    impurity['atributo_origem']=impurity.atributo_codificado.map(origin)
    grouped=impurity.groupby('atributo_origem',as_index=False).importancia.sum().sort_values('importancia',ascending=False)
    dest=ROOT/'reports/experiments/random_forest/interpretabilidade'/id; dest.mkdir(parents=True,exist_ok=True)
    perm.to_csv(dest/'permutacao_treino.csv',index=False); grouped.to_csv(dest/'impureza_agrupada.csv',index=False)
    fig,ax=plt.subplots(1,2,figsize=(12,5.5)); a=grouped.head(12).iloc[::-1]; b=perm.head(12).iloc[::-1]
    ax[0].barh(a.atributo_origem,a.importancia); ax[0].set(title='Impureza agregada por atributo',xlabel='Importância')
    ax[1].barh(b.atributo_entrada,b.importancia_media,xerr=b.desvio); ax[1].set(title='Permutação em amostra de treino',xlabel='Queda média de ROC-AUC')
    fig.suptitle(id,fontsize=12); fig.tight_layout(); destfig=ROOT/'reports/figures/random_forest'; destfig.mkdir(parents=True,exist_ok=True); fig.savefig(destfig/f'importancia_{id}.png',dpi=140,bbox_inches='tight'); plt.close(fig)
    (dest/'metadata.json').write_text(json.dumps({'modelo':id,'amostra':len(indexes),'repeticoes':3,'aviso':'Treino usado para interpretação, com risco de otimismo; impureza favorece variáveis com muitas divisões. Não indica causalidade.'},ensure_ascii=False,indent=2),encoding='utf8')
    print('Importâncias agregadas:',id,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--model-id',required=True); p.add_argument('--sample',type=int,default=200); a=p.parse_args(); run(a.model_id,a.sample)
