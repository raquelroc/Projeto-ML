"""Importância nativa e SHAP agregado; nenhuma linha individual é exportada."""
import argparse
from pathlib import Path
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import Pool
from src.data_loader import ROOT
from .data_preparation import load_scenarios
from .experiment_tracker import registry


def run(scenario='A',sample=50):
    rows=registry(); rows=rows[(rows.algorithm=='CatBoostClassifier')&(rows.scenario==scenario)&(rows.status=='concluido')]
    if rows.empty: raise ValueError('Nenhum CatBoost concluído no cenário')
    baseline=rows[rows.experiment_id==f'{scenario}_CB01_baseline_native']
    row=baseline.iloc[-1] if len(baseline) else rows.iloc[-1]
    model=joblib.load(row.model_path)
    if model.preparer_.representation!='native': raise ValueError('A interpretação agregada requer baseline nativo')
    data,_=load_scenarios(); X=data[scenario]['treino']['X'].sample(n=min(sample,len(data[scenario]['treino']['X'])),random_state=42)
    matrix=model.prepared(X); pool=Pool(matrix,cat_features=model.preparer_.categoricals_)
    importance=model.model_.get_feature_importance(type='PredictionValuesChange')
    shap=model.model_.get_feature_importance(pool,type='ShapValues')[:,:-1]
    table=pd.DataFrame({'atributo':model.preparer_.columns_,'importancia_nativa':importance,'media_absoluta_shap_raw':np.mean(np.abs(shap),axis=0)}).sort_values('importancia_nativa',ascending=False)
    folder=ROOT/'reports/experiments/catboost'; folder.mkdir(parents=True,exist_ok=True); table.to_csv(folder/f'importancia_agregada_{scenario}.csv',index=False)
    figdir=ROOT/'reports/figures/catboost'/scenario; figdir.mkdir(parents=True,exist_ok=True)
    for field,name,label in [('importancia_nativa','importancia_nativa','PredictionValuesChange'),('media_absoluta_shap_raw','shap_agregado','Média absoluta SHAP (raw score)')]:
        top=table.nlargest(15,field).iloc[::-1]; fig,ax=plt.subplots(figsize=(10,7)); ax.barh(top.atributo,top[field],color='#4c72b0'); ax.set(xlabel=label,title=f'Importância agregada — treino, cenário {scenario}'); fig.tight_layout(); fig.savefig(figdir/(name+'.png'),dpi=130); plt.close(fig)
    print('Importâncias agregadas geradas:',scenario,'| amostra de treino:',len(X))


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--scenario',choices=['A','B','C'],default='A'); p.add_argument('--rows',type=int,default=50); a=p.parse_args(); run(a.scenario,a.rows)
