"""Executa experimentos locais sem avaliar ou prever no conjunto de teste."""
import argparse
import json
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
import imblearn
from sklearn.model_selection import StratifiedKFold
from sklearn.exceptions import ConvergenceWarning
from .data_preparation import load_scenarios
from .evaluation import evaluate
from .experiment_tracker import REGISTRY, registry, save_run
from .pipelines import make_pipeline
from src.data_loader import ROOT

warnings.filterwarnings('ignore',category=FutureWarning)


def configs(scenario):
    entries=[('D00_prior',{'dummy':True}), ('LR01_baseline',{}), ('LR02_balanced',{'class_weight':'balanced'}),
        ('LR02_weight_15',{'class_weight':{0:1,1:1.5}}),('LR02_weight_2',{'class_weight':{0:1,1:2}}),
        ('LR03_over_050',{'sampling':'over','ratio':.5}),('LR03_over_075',{'sampling':'over','ratio':.75}),('LR03_over_100',{'sampling':'over','ratio':1.0}),
        ('LR04_under_050',{'sampling':'under','ratio':.5}),('LR04_under_075',{'sampling':'under','ratio':.75}),('LR04_under_100',{'sampling':'under','ratio':1.0}),
        ('LR06_reduced',{'feature_set':'reduced'}),('LR06_no_digital',{'feature_set':'no_digital'}),('LR06_no_creditors',{'feature_set':'no_creditors'}),
        ('LR07_rare_5',{'min_frequency':5}),('LR07_rare_10',{'min_frequency':10}),('LR07_rare_20',{'min_frequency':20}),
        ('LR09_l1_01',{'penalty':'l1','solver':'liblinear','C':.1}),('LR09_l1_1',{'penalty':'l1','solver':'liblinear','C':1.0}),
        ('LR10_l2_001',{'C':.01}),('LR10_l2_01',{'C':.1}),('LR10_l2_10',{'C':10}),
        ('LR11_elastic_01',{'penalty':'elasticnet','solver':'saga','C':.1,'l1_ratio':.5}),
        ('LR12_woe',{'woe':True}),('LR12_woe_iv',{'woe':True,'min_iv':.02})]
    if scenario=='B': entries=[x for x in entries if x[0] in ['D00_prior','LR01_baseline','LR02_balanced','LR03_over_100','LR06_reduced','LR06_no_digital','LR07_rare_10','LR07_rare_20','LR09_l1_01','LR10_l2_01','LR12_woe']]
    return entries


def execute_one(name, scenario, cfg, parts, hashes, folds):
    ident=f'{scenario}_{name}'; train=parts['treino']; val=parts['validacao']
    existing=registry()
    if not existing.empty:
        candidates=existing[(existing.experiment_id==ident)&(existing.status=='concluido')&(existing.manifest_sha256==hashes['manifest_sha256'])]
        for _,row in candidates.iterrows():
            modelpath=Path(row.model_path); metadata_path=modelpath.parent/'metadata.json'
            if metadata_path.exists() and modelpath.exists():
                metadata=json.loads(metadata_path.read_text(encoding='utf-8'))
                if (metadata.get('hashes')==hashes and metadata.get('config')==json.loads(json.dumps(cfg))
                        and metadata.get('sklearn')==sklearn.__version__ and metadata.get('imblearn')==imblearn.__version__):
                    print('REUTILIZADO',ident,flush=True); return
    X,y=train['X'],train['y']; oof=np.full(len(y),np.nan); rows=[]; avisos=[]; t0=time.perf_counter()
    for i,(a,b) in enumerate(folds):
        model=make_pipeline(cfg); start=time.perf_counter()
        with warnings.catch_warnings(record=True) as registros:
            warnings.simplefilter('always', ConvergenceWarning)
            model.fit(X.iloc[a],y.iloc[a])
        avisos.extend(f'fold {i+1}: {w.message}' for w in registros if issubclass(w.category,ConvergenceWarning))
        fit=time.perf_counter()-start
        start=time.perf_counter(); proba=model.predict_proba(X.iloc[b])[:,1]; inference=time.perf_counter()-start
        oof[b]=proba; scores=evaluate(y.iloc[b],proba)
        rows.append({'fold':i+1,'n_treino':len(a),'n_validacao':len(b),'tempo_treino':fit,'tempo_inferencia':inference,**scores})
    model=make_pipeline(cfg); start=time.perf_counter()
    with warnings.catch_warnings(record=True) as registros:
        warnings.simplefilter('always', ConvergenceWarning)
        model.fit(X,y)
    avisos.extend(f'ajuste final: {w.message}' for w in registros if issubclass(w.category,ConvergenceWarning))
    fit=time.perf_counter()-start
    trainprob=model.predict_proba(X)[:,1]; valprob=model.predict_proba(val['X'])[:,1]
    metrics={'treino':evaluate(y,trainprob),'validacao':evaluate(val['y'],valprob),'oof_treino':evaluate(y,oof),'tempo_total_segundos':time.perf_counter()-t0,'tempo_ajuste_final_segundos':fit}
    predictions=pd.DataFrame({'id_cliente':val['ids'],'alvo':val['y'],'probabilidade':valprob})
    meta={'hashes':hashes,'config':json.loads(json.dumps(cfg)), 'algorithm':'DummyClassifier' if cfg.get('dummy') else 'LogisticRegression','features_iniciais':list(X.columns),'threshold':.5,'seed':42,'sklearn':sklearn.__version__,'imblearn':imblearn.__version__,'warnings_convergencia':avisos,'status':'ressalva_convergencia' if avisos else 'concluido','limitations':'Comportamental retrospectivo; sem garantia temporal.' if scenario=='C' else 'Disponibilidade temporal cadastral a confirmar.'}
    path=save_run(ident,scenario,cfg,model,metrics,pd.DataFrame(rows),predictions,meta)
    pd.DataFrame({'id_cliente':train['ids'],'alvo':y,'probabilidade_oof':oof}).to_csv(path/'treino_probabilidades_oof.csv',index=False)
    if cfg.get('woe'):
        mat=model.named_steps['matrix']; (path/'woe_iv.json').write_text(json.dumps({'iv':mat.iv_,'mapeamentos':mat.maps_},ensure_ascii=False,indent=2),encoding='utf-8')
    print('CONCLUIDO',ident, 'CV',round(pd.DataFrame(rows).roc_auc.mean(),4),'VAL',round(metrics['validacao']['roc_auc'],4),'seg',round(time.perf_counter()-t0,1),flush=True)


def run(scenarios=('A','B','C'), only_baseline=False):
    data,hashes=load_scenarios()
    folds_path=ROOT/'reports/experiments/logistic_regression'; folds_path.mkdir(parents=True,exist_ok=True)
    for scenario in scenarios:
        train=data[scenario]['treino']; splitter=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
        folds=list(splitter.split(train['X'],train['y']))
        pd.DataFrame([{'id_cliente':train['ids'].iloc[j], 'fold_validacao':i+1} for i,(_,ind) in enumerate(folds) for j in ind]).to_csv(folds_path/f'folds_{scenario}.csv',index=False)
        for name,cfg in configs(scenario):
            if only_baseline and name not in ('D00_prior','LR01_baseline'): continue
            try: execute_one(name,scenario,cfg,data[scenario],hashes,folds)
            except Exception as exc:
                print('FALHOU',scenario,name,repr(exc),flush=True)
                failure={'experiment_id':f'{scenario}_{name}','scenario':scenario,'status':'falhou','reason':repr(exc),'config':json.dumps(cfg),'manifest_sha256':hashes['manifest_sha256']}
                REGISTRY.parent.mkdir(parents=True,exist_ok=True)
                pd.DataFrame([failure]).to_json(folds_path/f'failure_{scenario}_{name}.json',orient='records',force_ascii=False,indent=2)


if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--baseline',action='store_true'); ap.add_argument('--scenario',choices=['A','B','C','all'],default='all'); args=ap.parse_args()
    run(('A','B','C') if args.scenario=='all' else (args.scenario,),args.baseline)
