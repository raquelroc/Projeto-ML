"""Indexa calibrações e falhas preservadas no registro central."""
import json
from pathlib import Path
import pandas as pd
from .experiment_tracker import REGISTRY, MODELS
from src.data_loader import ROOT


def run():
    original=pd.read_csv(REGISTRY); cols=list(original.columns); seen=set(original.model_path.dropna().astype(str))
    additions=[]
    for meta in (MODELS/'calibracao').glob('*/*/run_*/metadata.json'):
        obj=json.loads(meta.read_text(encoding='utf-8')); path=str(meta.parent/'pipeline.joblib')
        if path in seen: continue
        v=obj['metricas_validacao']; row={'experiment_id':Path(obj['origem']).parents[1].name+'_calibracao_'+obj['metodo'], 'scenario':obj['cenario'], 'algorithm':'CalibratedClassifierCV','config':json.dumps({'method':obj['metodo'],'parent':obj['origem']},ensure_ascii=False),'model_path':path,'status':'concluido','manifest_sha256':obj['hashes']['manifest_sha256']}
        row.update({'validation_'+k:value for k,value in v.items()}); additions.append(row)
    for f in (ROOT/'reports/experiments/logistic_regression').glob('failure_*.json'):
        item=json.loads(f.read_text(encoding='utf-8'))[0]
        if any((original.experiment_id == item['experiment_id']) & (original.status == 'falhou')): continue
        additions.append({'experiment_id':item['experiment_id'],'scenario':item['scenario'],'algorithm':'LogisticRegression','config':item['config'],'status':'falhou','manifest_sha256':item['manifest_sha256']})
    if additions:
        pd.DataFrame(additions).reindex(columns=cols).to_csv(REGISTRY,mode='a',header=False,index=False,encoding='utf-8')
    print('Registros adicionais:',len(additions))


if __name__=='__main__': run()
