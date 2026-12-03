"""Calibração sigmoid/isotônica treinada em folds internos; teste nunca é acessado."""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from .catboost_experiments import FOLDS, MODELS, atomic_append
from .catboost_model import fold_indices, sha256
from .catboost_queue import validate_saved
from .data_preparation import load_scenarios
from .evaluation import evaluate
from .experiment_tracker import registry


def run(scenario,model_id,methods=('sigmoid','isotonic')):
    data,hashes=load_scenarios(); reg=registry()
    candidates=reg[(reg.experiment_id==model_id)&(reg.scenario==scenario)&(reg.algorithm=='CatBoostClassifier')&(reg.status=='concluido')]
    if candidates.empty: raise ValueError('Modelo concluído não encontrado')
    row=candidates.iloc[-1]; folder=Path(row.model_path).parent; metadata=json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
    fold_path=FOLDS/f'folds_{scenario}.csv'; fold_hash=sha256(fold_path)
    ok,reason=validate_saved(folder,scenario,metadata['signature']['config'],data,hashes,fold_hash)
    if not ok: raise ValueError('Modelo de origem inválido: '+reason)
    train=data[scenario]['treino']; val=data[scenario]['validacao']; folds=fold_indices(train['ids'],scenario,fold_path)
    base=joblib.load(folder/'pipeline.joblib')
    for method in methods:
        if method not in ('sigmoid','isotonic'): raise ValueError(f'Método inválido: {method}')
        target=MODELS/'calibration'/scenario/f'{model_id}_{method}'; target.mkdir(parents=True,exist_ok=True); number=1
        while (target/f'run_{number:03d}').exists(): number+=1
        dest=target/f'run_{number:03d}'; dest.mkdir(); start=time.perf_counter()
        try:
            # Cada estimador usa apenas o treino do fold; o calibrador recebe o fold retido sem reamostragem.
            calibrator=CalibratedClassifierCV(estimator=clone(base),method=method,cv=folds)
            calibrator.fit(train['X'],train['y']); probabilities=calibrator.predict_proba(val['X'])[:,1]
            metrics=evaluate(val['y'],probabilities); joblib.dump(calibrator,dest/'pipeline.joblib')
            for i,part in enumerate(calibrator.calibrated_classifiers_,1):
                part.estimator.model_.save_model(str(dest/f'model_fold_{i}.cbm'))
            pd.DataFrame({'id_cliente':val['ids'],'alvo':val['y'],'probabilidade':probabilities}).to_csv(dest/'validacao_probabilidades.csv',index=False)
            info={'status':'concluido','origem':str(folder/'pipeline.joblib'),'cenario':scenario,'metodo':method,'hashes':hashes,'fold_sha256':fold_hash,'metricas_validacao':metrics,'tempo_segundos':time.perf_counter()-start,'observacao':'Calibração por folds de treino; sem OOF calibrado aninhado para seleção de threshold.'}
            (dest/'metadata.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
            record={'experiment_id':f'{scenario}_CB18_{model_id}_{method}','scenario':scenario,'algorithm':'CalibratedClassifierCV','config':json.dumps({'origem':model_id,'metodo':method}),'status':'concluido','manifest_sha256':hashes['manifest_sha256'],'model_path':str(dest/'pipeline.joblib'),'created_utc':datetime.now(timezone.utc).isoformat(),**{'validation_'+k:v for k,v in metrics.items()}}
            atomic_append(record); print('CALIBRADO',scenario,model_id,method,flush=True)
        except Exception as exc:
            (dest/'falha.json').write_text(json.dumps({'status':'falhou','erro':repr(exc)},ensure_ascii=False,indent=2),encoding='utf-8')
            raise


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--scenario',choices=['A','B','C'],required=True); p.add_argument('--model-id',required=True); p.add_argument('--methods',nargs='+',default=['sigmoid','isotonic'])
    a=p.parse_args(); run(a.scenario,a.model_id,a.methods)
