"""Calibração sigmoid e isotônica em folds de treino, sem usar teste."""
import argparse
import json
import time
from pathlib import Path
from datetime import datetime,timezone
import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from src.data_loader import ROOT
from .data_preparation import load_scenarios
from .catboost_model import fold_indices,sha256
from .catboost_experiments import atomic_append
from .evaluation import evaluate
from .experiment_tracker import registry
from .random_forest_experiments import FOLDS,plan,signature,verify


def run(model_ids,methods=('sigmoid','isotonic')):
    data,hashes=load_scenarios(); df=registry(); available={i['id']:i for i in plan()}
    for ident in model_ids:
        item=available[ident]; scenario=item['scenario']; fold_file=FOLDS/f'folds_{scenario}.csv'; fold_hash=sha256(fold_file)
        reg=df[(df.experiment_id==ident)&(df.status=='concluido')&(df.algorithm=='RandomForestClassifier')]
        if reg.empty: raise ValueError('Modelo não encontrado: '+ident)
        source=Path(reg.iloc[-1].model_path).parent
        if not verify(source,item,signature(item,hashes,fold_hash),data): raise ValueError('Modelo não verificável: '+ident)
        base=joblib.load(source/'pipeline.joblib'); train=data[scenario]['treino']; val=data[scenario]['validacao']; folds=fold_indices(train['ids'],scenario,fold_file)
        for method in methods:
            if method not in ('sigmoid','isotonic'): raise ValueError('Método inválido')
            parent=ROOT/'models/random_forest/calibration'/scenario/f'{ident}_{method}'; parent.mkdir(parents=True,exist_ok=True); n=1
            reused=False
            for saved in sorted(parent.glob('run_*'),reverse=True):
                try:
                    meta=json.loads((saved/'metadata.json').read_text(encoding='utf8'))
                    predictions=pd.read_csv(saved/'validacao_probabilidades.csv'); loaded=joblib.load(saved/'pipeline.joblib')
                    import numpy as np
                    if meta['status']=='concluido' and meta['hashes']==hashes and meta['fold_sha256']==fold_hash and meta['source_sha256']==sha256(source/'pipeline.joblib') and np.allclose(predictions.probabilidade,loaded.predict_proba(val['X'])[:,1]):
                        print('CALIBRADOR VALIDADO',ident,method,flush=True); reused=True; break
                except Exception: pass
            if reused: continue
            while (parent/f'run_{n:03d}').exists(): n+=1
            dest=parent/f'run_{n:03d}'; dest.mkdir(); start=time.perf_counter()
            try:
                model=CalibratedClassifierCV(estimator=clone(base),method=method,cv=folds)
                model.fit(train['X'],train['y']); p=model.predict_proba(val['X'])[:,1]; metrics=evaluate(val['y'],p)
                joblib.dump(model,dest/'pipeline.joblib')
                pd.DataFrame({'id_cliente':val['ids'],'alvo':val['y'],'probabilidade':p}).to_csv(dest/'validacao_probabilidades.csv',index=False)
                meta={'status':'concluido','modelo_origem':ident,'source_sha256':sha256(source/'pipeline.joblib'),'metodo':method,'hashes':hashes,'fold_sha256':fold_hash,'tempo_segundos':time.perf_counter()-start,'validacao':metrics,'aviso':'Calibração por folds internos sem reamostrar o fold de calibração; thresholds calibrados aninhados não foram estimados.'}
                (dest/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf8')
                loaded=joblib.load(dest/'pipeline.joblib')
                import numpy as np
                if not np.allclose(p,loaded.predict_proba(val['X'])[:,1]): raise ValueError('Falha ao reproduzir o calibrador')
                atomic_append({'experiment_id':f'{ident}_calibrado_{method}','scenario':scenario,'algorithm':'RandomForestCalibrated','config':json.dumps({'origem':ident,'metodo':method}),'status':'concluido','manifest_sha256':hashes['manifest_sha256'],'model_path':str(dest/'pipeline.joblib'),'created_utc':datetime.now(timezone.utc).isoformat(),**{'validation_'+k:v for k,v in metrics.items()}})
                print('CALIBRADO',ident,method,'Brier',round(metrics['brier_score'],4),flush=True)
            except Exception as exc:
                (dest/'falha.json').write_text(json.dumps({'erro':repr(exc)},ensure_ascii=False),encoding='utf8'); raise


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--models',nargs='+',required=True); p.add_argument('--methods',nargs='+',default=['sigmoid','isotonic']); a=p.parse_args(); run(a.models,a.methods)
