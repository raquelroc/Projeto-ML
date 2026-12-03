"""Experimentos CatBoost com folds existentes e teste reservado."""
import argparse
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import catboost
import sklearn
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from src.data_loader import ROOT
from .data_preparation import load_scenarios
from .evaluation import evaluate
from .experiment_tracker import REGISTRY
from .catboost_model import CatPipeline, NativePreparer, fold_indices, sha256
from .catboost_groups import GroupCatPipeline, select_inputs
from .pipelines import FoldFeatures

MODELS=ROOT/'models/catboost'
FOLDS=ROOT/'reports/experiments/logistic_regression'
RUNS=ROOT/'reports/experiments/catboost'
GROUPS={'A':'application','B':'application_matched','C':'behavioral'}


def configs(scenario):
    c=[('CB01_baseline_native',{}), ('CB02_onehot',{'representation':'onehot'}),
       ('CB03_rare_5',{'min_frequency':5}),('CB03_rare_10',{'min_frequency':10}),('CB03_rare_20',{'min_frequency':20}),
       ('CB04_onehot_5',{'cat_params':{'one_hot_max_size':5}}),('CB04_onehot_10',{'cat_params':{'one_hot_max_size':10}}),('CB04_ctr_2',{'cat_params':{'max_ctr_complexity':2}}),('CB04_ordered',{'cat_params':{'boosting_type':'Ordered'}}),
       ('CB05_balanced',{'cat_params':{'auto_class_weights':'Balanced'}}),('CB05_sqrt',{'cat_params':{'auto_class_weights':'SqrtBalanced'}}),
       ('CB06_weight_15',{'cat_params':{'class_weights':[1,1.5]}}),('CB06_weight_2',{'cat_params':{'class_weights':[1,2]}}),('CB06_weight_3',{'cat_params':{'class_weights':[1,3]}}),
       ('CB07_over_050',{'sampling':'over','ratio':.5}),('CB07_over_075',{'sampling':'over','ratio':.75}),('CB07_over_100',{'sampling':'over','ratio':1.}),
       ('CB08_under_050',{'sampling':'under','ratio':.5}),('CB08_under_075',{'sampling':'under','ratio':.75}),('CB08_under_100',{'sampling':'under','ratio':1.}),
       ('CB09_depth_2',{'cat_params':{'depth':2}}),('CB09_depth_3',{'cat_params':{'depth':3}}),('CB09_depth_4',{'cat_params':{'depth':4}}),('CB09_depth_5',{'cat_params':{'depth':5}}),('CB09_depth_8',{'cat_params':{'depth':8}}),
       ('CB10_iter_200',{'cat_params':{'iterations':200}}),('CB10_iter_1000',{'cat_params':{'iterations':1000}}),('CB10_lr_001_iter_1500',{'cat_params':{'iterations':1500,'learning_rate':.01}}),('CB10_lr_005_iter_500',{'cat_params':{'iterations':500,'learning_rate':.05}}),('CB10_lr_01_iter_200',{'cat_params':{'iterations':200,'learning_rate':.1}}),
       ('CB11_l2_1',{'cat_params':{'l2_leaf_reg':1}}),('CB11_l2_10',{'cat_params':{'l2_leaf_reg':10}}),('CB11_l2_20',{'cat_params':{'l2_leaf_reg':20}}),('CB11_l2_50',{'cat_params':{'l2_leaf_reg':50}}),('CB11_l2_100',{'cat_params':{'l2_leaf_reg':100}}),
       ('CB12_strength_5',{'cat_params':{'random_strength':5}}),('CB12_bayes_2',{'cat_params':{'bootstrap_type':'Bayesian','bagging_temperature':2}}),('CB12_bernoulli_08',{'cat_params':{'bootstrap_type':'Bernoulli','subsample':.8}}),('CB12_rsm_08',{'cat_params':{'rsm':.8}}),
       ('CB14_reduzido',{'feature_set':'reduzido'}),('CB15_sem_digital',{'feature_set':'sem_digital'}),('CB15_sem_credores',{'feature_set':'sem_credores'}),
       ('CB13_early',{'early_stopping':True,'max_iterations':1500,'early_rounds':50})]
    if scenario=='C': c.append(('CB15_sem_atraso',{'feature_set':'sem_atraso'}))
    if scenario=='C':
        c.extend((f'CB15_grupo_{group}',{'input_group':group}) for group in ('frequencia','valores','intervalos','pagamentos'))
    if scenario=='A':
        c.extend((f'CB15_{group}',{'input_group':group}) for group in ('cnae_divisao','cnae_grupo','cnae_classe','cnae_subclasse'))
    if scenario=='B': c=[v for v in c if v[0] in {'CB01_baseline_native','CB02_onehot','CB03_rare_5','CB03_rare_10','CB03_rare_20','CB05_balanced','CB05_sqrt','CB06_weight_2','CB09_depth_4','CB11_l2_10','CB15_sem_digital'}]
    return c


def internal_tree_count(X,y,cfg, seed):
    """Seleciona iterações numa subdivisão interna, sem ver o fold externo."""
    if cfg.get('input_group'): X=select_inputs(X,cfg['input_group'])
    a,b=train_test_split(np.arange(len(y)),test_size=.2,stratify=np.asarray(y),random_state=seed)
    inner=X.iloc[a]; monitor=X.iloc[b]; ya=np.asarray(y)[a]; yb=np.asarray(y)[b]
    builder=FoldFeatures().fit(inner,ya)
    train_features=builder.transform(inner); monitor_features=builder.transform(monitor)
    prep=NativePreparer(cfg.get('representation','native'),cfg.get('min_frequency'),cfg.get('feature_set','todas')).fit(train_features)
    train=prep.transform(train_features); valid=prep.transform(monitor_features)
    params={'iterations':cfg.get('max_iterations',1500),'depth':6,'learning_rate':.03,'l2_leaf_reg':3,'loss_function':'Logloss','eval_metric':'AUC','random_seed':42,'task_type':'CPU','verbose':False,'allow_writing_files':False,'thread_count':2}
    params.update(cfg.get('cat_params',{}))
    model=CatBoostClassifier(**params)
    model.fit(train,ya,cat_features=prep.categoricals_ if prep.representation=='native' else None,eval_set=(valid,yb),early_stopping_rounds=cfg.get('early_rounds',50),use_best_model=True)
    return max(1,model.best_iteration_+1),{'n_fit_interno':len(a),'n_monitoramento_interno':len(b),'best_iteration':int(model.best_iteration_)}


def atomic_append(row):
    header=pd.read_csv(REGISTRY,nrows=0).columns.tolist()
    pd.DataFrame([row]).reindex(columns=header).to_csv(REGISTRY,mode='a',header=False,index=False,encoding='utf-8')


def experiment(scenario,name,cfg,data,hashes,folds,fold_hash,allow_reuse=True):
    ident=f'{scenario}_{name}'; folder=MODELS/GROUPS[scenario]/ident
    codehash=sha256(ROOT/'src/modeling/catboost_model.py')
    signature={'hashes':hashes,'fold_sha256':fold_hash,'codigo_sha256':codehash,'catboost_version':catboost.__version__,'config':cfg}
    if cfg.get('input_group'): signature['codigo_grupos_sha256']=sha256(ROOT/'src/modeling/catboost_groups.py')
    # Não reutiliza execução de dados, código ou biblioteca incompatíveis.
    for previous in sorted(folder.glob('run_*/metadata.json')) if allow_reuse else []:
        metadata=json.loads(previous.read_text(encoding='utf-8'))
        if metadata.get('signature')==signature and metadata.get('status')=='concluido' and (previous.parent/'pipeline.joblib').exists() and (previous.parent/'model.cbm').exists():
            print('REUTILIZADO',ident,flush=True); return previous.parent
    train=data[scenario]['treino']; valid=data[scenario]['validacao']; X=train['X']; y=train['y']
    oof=np.full(len(y),np.nan); results=[]; counts=[]; start=time.perf_counter()
    for i,(a,b) in enumerate(folds):
        fold_cfg={k:v for k,v in cfg.items() if k not in ('early_stopping','max_iterations','early_rounds')}
        info={}
        if cfg.get('early_stopping'):
            count,info=internal_tree_count(X.iloc[a],y.iloc[a],cfg,42+i); counts.append(count)
            fold_cfg['cat_params']={**fold_cfg.get('cat_params',{}),'iterations':count}
        model=(GroupCatPipeline(fold_cfg) if fold_cfg.get('input_group') else CatPipeline(fold_cfg)); before=time.perf_counter(); model.fit(X.iloc[a],y.iloc[a]); fit_time=time.perf_counter()-before
        before=time.perf_counter(); p=model.predict_proba(X.iloc[b])[:,1]; infer=time.perf_counter()-before
        oof[b]=p; results.append({'fold':i+1,'n_treino':len(a),'n_avaliacao':len(b),'tempo_treino':fit_time,'tempo_inferencia':infer,'n_arvores':model.tree_count_,**info,**evaluate(y.iloc[b],p)})
        print('FOLD',ident,i+1,'de 5; ajuste',round(fit_time,1),'s',flush=True)
    final_cfg={k:v for k,v in cfg.items() if k not in ('early_stopping','max_iterations','early_rounds')}
    if counts: final_cfg['cat_params']={**final_cfg.get('cat_params',{}),'iterations':int(np.median(counts))}
    model=(GroupCatPipeline(final_cfg) if final_cfg.get('input_group') else CatPipeline(final_cfg)); before=time.perf_counter(); model.fit(X,y); final_time=time.perf_counter()-before
    before=time.perf_counter(); pv=model.predict_proba(valid['X'])[:,1]; infer_time=time.perf_counter()-before
    pt=model.predict_proba(X)[:,1]
    metrics={'treino':evaluate(y,pt),'validacao':evaluate(valid['y'],pv),'oof_treino':evaluate(y,oof),'tempo_total_segundos':time.perf_counter()-start,'tempo_ajuste_final_segundos':final_time,'tempo_inferencia_validacao_segundos':infer_time}
    folder.mkdir(parents=True,exist_ok=True); n=1
    while (folder/f'run_{n:03d}').exists(): n+=1
    output=folder/f'run_{n:03d}'; output.mkdir(exist_ok=False)
    joblib.dump(model,output/'pipeline.joblib'); model.model_.save_model(str(output/'model.cbm'))
    (output/'parameters.json').write_text(json.dumps({'config':cfg,'config_final':final_cfg,'parametros_catboost_efetivos':model.model_.get_all_params()},ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    (output/'metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    feature_names=model.preparer_.columns_
    (output/'feature_names.json').write_text(json.dumps(feature_names,ensure_ascii=False,indent=2),encoding='utf-8')
    (output/'categorical_features.json').write_text(json.dumps(model.preparer_.categoricals_,ensure_ascii=False,indent=2),encoding='utf-8')
    encoded_names=(model.preparer_.numeric_ + model.preparer_.encoder_.get_feature_names_out(model.preparer_.categoricals_).tolist()) if model.preparer_.representation=='onehot' else feature_names
    (output/'feature_names_encoded.json').write_text(json.dumps(encoded_names,ensure_ascii=False,indent=2),encoding='utf-8')
    (output/'training_history.json').write_text(json.dumps(model.model_.get_evals_result(),ensure_ascii=False,indent=2),encoding='utf-8')
    pd.DataFrame(results).to_csv(output/'cv_results.csv',index=False)
    pd.DataFrame({'id_cliente':valid['ids'],'alvo':valid['y'],'probabilidade':pv}).to_csv(output/'validacao_probabilidades.csv',index=False)
    pd.DataFrame({'id_cliente':train['ids'],'alvo':y,'probabilidade_oof':oof}).to_csv(output/'treino_probabilidades_oof.csv',index=False)
    entrada_ajustada=model.input_data(X) if hasattr(model,'input_data') else X
    excluidas=sorted((set(X.columns)-set(entrada_ajustada.columns)) | (set(model.builder_.transform(entrada_ajustada).columns)-set(feature_names)))
    info={'experiment_id':ident,'scenario':scenario,'signature':signature,'status':'concluido','python':platform.python_version(),'sklearn':sklearn.__version__,'catboost':catboost.__version__,'features':feature_names,'features_excluidas':excluidas,'n_apos_representacao':len(encoded_names),'categoricas':model.preparer_.categoricals_,'raras_por_atributo':model.preparer_.rare_counts_,'contagens_antes':model.original_class_counts_,'contagens_apos':model.resampled_class_counts_,'arvores':model.tree_count_,'tempo_treino_segundos':final_time,'tempo_inferencia_segundos':infer_time,'limiar':.5,'calibracao':'nenhuma','created_utc':datetime.now(timezone.utc).isoformat(),'limitacao':'Comportamental retrospectivo; disponibilidade temporal não comprovada.'}
    (output/'metadata.json').write_text(json.dumps(info,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    cv=pd.DataFrame(results)
    row={'experiment_id':ident,'scenario':scenario,'algorithm':'CatBoostClassifier','config':json.dumps(cfg,ensure_ascii=False,sort_keys=True),'cv_roc_auc_mean':cv.roc_auc.mean(),'cv_roc_auc_std':cv.roc_auc.std(),'cv_average_precision_mean':cv.average_precision.mean(),'train_roc_auc':metrics['treino']['roc_auc'],**{'validation_'+k:v for k,v in metrics['validacao'].items()},'model_path':str(output/'pipeline.joblib'),'status':'concluido','manifest_sha256':hashes['manifest_sha256'],'created_utc':info['created_utc']}
    atomic_append(row)
    print('CONCLUIDO',ident,'CV',round(cv.roc_auc.mean(),4),'VAL',round(metrics['validacao']['roc_auc'],4),'segundos',round(time.perf_counter()-start,1),flush=True)
    return output


def run(scenarios='ABC',baseline=False,only=None):
    data,hashes=load_scenarios(); RUNS.mkdir(parents=True,exist_ok=True)
    for scenario in scenarios:
        if only and only not in {name for name,_ in configs(scenario)}: raise ValueError(f'Configuração {only} não disponível no cenário {scenario}')
        fold_path=FOLDS/f'folds_{scenario}.csv'; folds=fold_indices(data[scenario]['treino']['ids'],scenario,fold_path); fold_hash=sha256(fold_path)
        for name,cfg in configs(scenario):
            if baseline and name!='CB01_baseline_native': continue
            if only and name!=only: continue
            try: experiment(scenario,name,cfg,data,hashes,folds,fold_hash)
            except Exception as exc:
                info={'experiment_id':f'{scenario}_{name}','scenario':scenario,'algorithm':'CatBoostClassifier','config':json.dumps(cfg),'status':'falhou','manifest_sha256':hashes['manifest_sha256'],'created_utc':datetime.now(timezone.utc).isoformat()}
                atomic_append(info)
                err=RUNS/f"falha_{scenario}_{name}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')}.json"
                err.write_text(json.dumps({**info,'erro':repr(exc)},ensure_ascii=False,indent=2),encoding='utf-8')
                print('FALHOU',info['experiment_id'],repr(exc),flush=True)
                raise


if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--baseline',action='store_true'); ap.add_argument('--scenario',choices=['A','B','C','all'],default='all'); ap.add_argument('--only',help='Nome da configuração, por exemplo CB15_sem_atraso'); args=ap.parse_args()
    run('ABC' if args.scenario=='all' else args.scenario,args.baseline,args.only)
