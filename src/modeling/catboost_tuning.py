"""Busca retomável de CatBoost no treino; validação externa só para o finalista."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import catboost
from .catboost_experiments import FOLDS, RUNS, experiment
from .catboost_model import CatPipeline, fold_indices, sha256
from .data_preparation import load_scenarios
from .evaluation import evaluate
from src.data_loader import ROOT


def sample_configs(n=30,seed=42):
    rng=np.random.RandomState(seed); result=[]
    for _ in range(n):
        params={'depth':int(rng.randint(2,9)), 'iterations':int(rng.choice([200,500,1000,1500])),
                'learning_rate':float(np.exp(rng.uniform(np.log(.01),np.log(.15)))),
                'l2_leaf_reg':float(np.exp(rng.uniform(np.log(1),np.log(100)))),
                'random_strength':float(rng.uniform(0,10)), 'one_hot_max_size':int(rng.choice([2,5,10])),
                'max_ctr_complexity':int(rng.choice([1,2])), 'boosting_type':str(rng.choice(['Plain','Ordered']))}
        if rng.rand()<.5: params['auto_class_weights']='Balanced'
        frequency=rng.choice([None,5,10,20])
        result.append({'min_frequency':None if frequency is None else int(frequency),'cat_params':params})
    return result


def run(scenario,n_iter=30):
    data,hashes=load_scenarios(); train=data[scenario]['treino']; X,y=train['X'],train['y']
    fold_path=FOLDS/f'folds_{scenario}.csv'; folds=fold_indices(train['ids'],scenario,fold_path)
    signature={'hashes':hashes,'catboost':catboost.__version__,'modelo_sha256':sha256(ROOT/'src/modeling/catboost_model.py'),'fold_sha256':sha256(fold_path),'seed':42,'n_iter':n_iter}
    parent=RUNS/'busca'/scenario; parent.mkdir(parents=True,exist_ok=True); dest=None
    for path in sorted(parent.glob('run_*/signature.json')):
        if json.loads(path.read_text(encoding='utf-8'))==signature: dest=path.parent; break
    if dest is None:
        i=1
        while (parent/f'run_{i:03d}').exists(): i+=1
        dest=parent/f'run_{i:03d}'; dest.mkdir(); (dest/'signature.json').write_text(json.dumps(signature,ensure_ascii=False,indent=2),encoding='utf-8')
    journal=dest/'tentativas.jsonl'; records=[]
    if journal.exists(): records=[json.loads(line) for line in journal.read_text(encoding='utf-8').splitlines() if line.strip()]
    done={x['tentativa'] for x in records if x['status']=='concluido'}
    for i,cfg in enumerate(sample_configs(n_iter),1):
        if i in done: continue
        result={'tentativa':i,'config':cfg,'folds':[],'status':'em_andamento'}; start=time.perf_counter()
        try:
            for fold,(a,b) in enumerate(folds,1):
                model=CatPipeline(cfg); model.fit(X.iloc[a],y.iloc[a]); p=model.predict_proba(X.iloc[b])[:,1]
                result['folds'].append({'fold':fold,**evaluate(y.iloc[b],p)})
            result['roc_auc_media']=float(np.mean([f['roc_auc'] for f in result['folds']]))
            result['roc_auc_desvio']=float(np.std([f['roc_auc'] for f in result['folds']],ddof=1))
            result['status']='concluido'
        except Exception as exc: result.update(status='falhou',erro=repr(exc))
        result['tempo_segundos']=time.perf_counter()-start
        with journal.open('a',encoding='utf-8') as f: f.write(json.dumps(result,ensure_ascii=False,default=str)+'\n')
        records.append(result); print(scenario,'tentativa',i,'de',n_iter,result['status'],flush=True)
    valid=[x for x in records if x['status']=='concluido']
    if not valid: raise RuntimeError('Nenhuma tentativa concluída na busca.')
    best=max(valid,key=lambda x:x['roc_auc_media'])
    (dest/'melhor_cv.json').write_text(json.dumps(best,ensure_ascii=False,indent=2),encoding='utf-8')
    # Só a configuração escolhida por CV é ajustada e avaliada na validação externa.
    experiment(scenario,'CB17_tuned',best['config'],data,hashes,folds,sha256(fold_path))


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--scenario',required=True,choices=['A','B','C']); parser.add_argument('--n-iter',type=int,default=30)
    args=parser.parse_args(); run(args.scenario,args.n_iter)
