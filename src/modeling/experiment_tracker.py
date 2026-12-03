"""Persistência local versionada e índice comum para experimentos."""
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import joblib
import pandas as pd
from src.data_loader import ROOT

REGISTRY=ROOT/'reports'/'experiments'/'experiment_registry.csv'
MODELS=ROOT/'models'/'logistic_regression'


def save_run(experiment_id, scenario, config, model, metrics, cv, predictions, metadata):
    folder=MODELS / {'A':'application','B':'application_matched','C':'behavioral'}[scenario] / experiment_id
    folder.mkdir(parents=True,exist_ok=True)
    run=1
    while (folder/f'run_{run:03d}').exists(): run += 1
    target=folder/f'run_{run:03d}'
    target.mkdir(exist_ok=False)
    joblib.dump(model,target/'pipeline.joblib')
    def write(name,obj): (target/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    write('parameters.json',config); write('metrics.json',metrics)
    metadata.update({'experiment_id':experiment_id,'scenario':scenario,'model_path':str(target/'pipeline.joblib'),'status':metadata.get('status','concluido'),'created_utc':datetime.now(timezone.utc).isoformat()})
    cv.to_csv(target/'cv_results.csv',index=False)
    predictions.to_csv(target/'validacao_probabilidades.csv',index=False)
    if not config.get('dummy'):
        names=model.named_steps['matrix'].get_feature_names_out().tolist()
        write('feature_names.json',names)
        pd.DataFrame({'feature':names,'coeficiente':model.named_steps['model'].coef_[0]}).to_csv(target/'coeficientes.csv',index=False)
    write('metadata.json',metadata)
    row={'experiment_id':experiment_id,'scenario':scenario,'algorithm':'DummyClassifier' if config.get('dummy') else 'LogisticRegression','config':json.dumps(config,ensure_ascii=False,sort_keys=True),
         'cv_roc_auc_mean':float(cv.roc_auc.mean()),'cv_roc_auc_std':float(cv.roc_auc.std()),'cv_average_precision_mean':float(cv.average_precision.mean()),
         'train_roc_auc':metrics['treino']['roc_auc'],'validation_roc_auc':metrics['validacao']['roc_auc'],'validation_average_precision':metrics['validacao']['average_precision'],
         **{'validation_'+k:v for k,v in metrics['validacao'].items()},'model_path':str(target/'pipeline.joblib'),'status':metadata['status'],'manifest_sha256':metadata['hashes']['manifest_sha256'],'created_utc':metadata['created_utc']}
    REGISTRY.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame([row]).to_csv(REGISTRY,mode='a',header=not REGISTRY.exists(),index=False,encoding='utf-8')
    return target


def registry(): return pd.read_csv(REGISTRY) if REGISTRY.exists() else pd.DataFrame()
def load_pipeline(path): return joblib.load(Path(path))
