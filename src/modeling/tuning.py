"""Busca aleatória condicional L2, exclusivamente no treino; teste nunca é carregado."""
import json
import time
import warnings
import numpy as np
import pandas as pd
import sklearn
import imblearn
from scipy.stats import loguniform
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from .data_preparation import load_scenarios
from .pipelines import make_pipeline
from .evaluation import evaluate
from .experiment_tracker import save_run

warnings.filterwarnings('ignore',category=FutureWarning)


def search_scenario(scenario, data, hashes):
    tr, val = data[scenario]['treino'],data[scenario]['validacao']; X,y=tr['X'],tr['y']
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    params={'model__C':loguniform(1e-4,1000), 'model__class_weight':[None,'balanced'], 'matrix__min_frequency':[None,5,10,20]}
    start=time.perf_counter()
    search=RandomizedSearchCV(make_pipeline({}),params,n_iter=30,scoring={'roc_auc':'roc_auc','average_precision':'average_precision'},refit='roc_auc',cv=cv,random_state=42,n_jobs=1,return_train_score=True,error_score='raise')
    search.fit(X,y); best=search.best_estimator_
    oof=np.full(len(y),np.nan); folds=[]
    for i,(a,b) in enumerate(cv.split(X,y)):
        from sklearn.base import clone
        model=clone(best); t=time.perf_counter(); model.fit(X.iloc[a],y.iloc[a]); sec=time.perf_counter()-t
        p=model.predict_proba(X.iloc[b])[:,1]; oof[b]=p; folds.append({'fold':i+1,'tempo_treino':sec,**evaluate(y.iloc[b],p)})
    metrics={'treino':evaluate(y,best.predict_proba(X)[:,1]),'validacao':evaluate(val['y'],best.predict_proba(val['X'])[:,1]),'oof_treino':evaluate(y,oof),'tempo_total_segundos':time.perf_counter()-start}
    pred=pd.DataFrame({'id_cliente':val['ids'],'alvo':val['y'],'probabilidade':best.predict_proba(val['X'])[:,1]})
    cfg={'search':'randomized_l2','n_iter':30,'parametros_vencedores':search.best_params_}
    metadata={'hashes':hashes,'config':cfg,'algorithm':'LogisticRegression','features_iniciais':list(X.columns),'threshold':.5,'seed':42,'sklearn':sklearn.__version__,'imblearn':imblearn.__version__,'search_space':{'C':'loguniform(1e-4,1000)','class_weight':[None,'balanced'],'min_frequency':[None,5,10,20]},'limitations':'Modelo retrospectivo para cenário C; teste reservado.'}
    path=save_run(f'{scenario}_LR13_tuned',scenario,cfg,best,metrics,pd.DataFrame(folds),pred,metadata)
    pd.DataFrame(search.cv_results_).to_csv(path/'busca_completa.csv',index=False)
    pd.DataFrame({'id_cliente':tr['ids'],'alvo':y,'probabilidade_oof':oof}).to_csv(path/'treino_probabilidades_oof.csv',index=False)
    print('BUSCA CONCLUIDA',scenario,'CV',search.best_score_,'validacao',metrics['validacao']['roc_auc'],'segundos',round(time.perf_counter()-start,1),flush=True)


if __name__=='__main__':
    data,hashes=load_scenarios()
    for scenario in 'ABC': search_scenario(scenario,data,hashes)
