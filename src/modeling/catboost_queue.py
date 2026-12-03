"""Fila de configurações com checkpoint e validação antes da reutilização.

Uma única instância da fila deve executar por vez. Teste nunca é previsto.
"""
import argparse
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
import catboost
import joblib
import numpy as np
import pandas as pd
import sklearn
from catboost import CatBoostClassifier
from src.data_loader import ROOT
from .data_preparation import load_scenarios
from .catboost_model import fold_indices, sha256
from .catboost_experiments import FOLDS, GROUPS, MODELS, RUNS, atomic_append, configs, experiment

STATE=RUNS/'fila_experimentos.json'  # versão legada, lida apenas como fallback
CHECKPOINTS=RUNS/'fila_checkpoints'
PRIORITY=[
    ('A','CB01_baseline_native'),('C','CB01_baseline_native'),('B','CB01_baseline_native'),
    ('A','CB02_onehot'),('C','CB09_depth_4'),('C','CB15_sem_atraso'),
    ('A','CB05_balanced'),('C','CB05_balanced'),('A','CB03_rare_10'),('C','CB03_rare_10'),
    ('A','CB05_sqrt'),('C','CB05_sqrt'),('A','CB06_weight_15'),('C','CB06_weight_15'),
    ('A','CB06_weight_2'),('C','CB06_weight_2'),('A','CB06_weight_3'),('C','CB06_weight_3'),
    ('A','CB03_rare_5'),('C','CB03_rare_5'),('A','CB03_rare_20'),('C','CB03_rare_20'),
    ('A','CB07_over_075'),('C','CB07_over_075'),('A','CB08_under_075'),('C','CB08_under_075'),
    ('B','CB05_balanced'),('B','CB03_rare_10'),('B','CB09_depth_4'),('B','CB11_l2_10'),
]


def write_state(state,directory=CHECKPOINTS):
    """Checkpoint imutável: evita substituição de arquivos bloqueada pelo OneDrive."""
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/f'{time.time_ns()}_{os.getpid()}.json'
    with path.open('x',encoding='utf-8') as f:
        json.dump(state,f,ensure_ascii=False,indent=2)


def load_state(directory=CHECKPOINTS,legacy=STATE):
    # Se ocorrer interrupção durante a gravação, ignora o JSON incompleto mais recente.
    for path in sorted(directory.glob('*.json'),reverse=True):
        try: return json.loads(path.read_text(encoding='utf-8'))
        except (OSError,json.JSONDecodeError): continue
    if legacy.exists():
        try: return json.loads(legacy.read_text(encoding='utf-8'))
        except (OSError,json.JSONDecodeError): pass
    return None


def plan():
    """Inclui prioritários e todas as configurações definidas, sem duplicação."""
    available={(s,name):cfg for s in 'ABC' for name,cfg in configs(s)}
    ordered=[x for x in PRIORITY if x in available]
    ordered += [x for x in available if x not in ordered]
    return [{'id':f'{s}_{name}','scenario':s,'name':name,'config':available[(s,name)],'status':'pendente','tentativas':0} for s,name in ordered]


def validate_saved(folder,scenario,cfg,data,hashes,fold_hash):
    """Confere proveniência, fold, arquivos e reprodução de probabilidades na validação."""
    required=['pipeline.joblib','model.cbm','metadata.json','parameters.json','metrics.json','cv_results.csv','feature_names.json','categorical_features.json','validacao_probabilidades.csv','treino_probabilidades_oof.csv']
    if not all((folder/name).is_file() for name in required): return False,'artefato ausente'
    try:
        meta=json.loads((folder/'metadata.json').read_text(encoding='utf-8')); sig=meta['signature']
        if (meta.get('status')!='concluido' or sig['hashes']!=hashes or sig['fold_sha256']!=fold_hash
                or sig['catboost_version']!=catboost.__version__ or sig['config']!=cfg
                or meta.get('sklearn')!=sklearn.__version__ or meta.get('python')!=platform.python_version()): return False,'dados, configuração, folds ou versões incompatíveis'
        current=sha256(ROOT/'src/modeling/catboost_model.py')
        if sig['codigo_sha256']!=current:
            historic=folder/'codigo_modelo.py'
            if not historic.exists() or sha256(historic)!=sig['codigo_sha256']: return False,'versão de código não verificável'
        if cfg.get('input_group') and sig.get('codigo_grupos_sha256')!=sha256(ROOT/'src/modeling/catboost_groups.py'): return False,'código de grupos incompatível'
        cv=pd.read_csv(folder/'cv_results.csv')
        if len(cv)!=5 or set(cv.fold)!={1,2,3,4,5} or cv.roc_auc.isna().any(): return False,'resultados CV incompletos'
        val=data[scenario]['validacao']; train=data[scenario]['treino']
        saved=pd.read_csv(folder/'validacao_probabilidades.csv'); oof=pd.read_csv(folder/'treino_probabilidades_oof.csv')
        if saved.id_cliente.duplicated().any() or oof.id_cliente.duplicated().any(): return False,'IDs duplicados'
        if set(saved.id_cliente)!=set(val['ids']) or set(oof.id_cliente)!=set(train['ids']): return False,'IDs incompatíveis com partições'
        model=joblib.load(folder/'pipeline.joblib'); native=CatBoostClassifier(); native.load_model(str(folder/'model.cbm'))
        expected=pd.DataFrame({'id_cliente':val['ids'],'p':model.predict_proba(val['X'])[:,1]})
        joined=saved.merge(expected,on='id_cliente',validate='one_to_one')
        if not np.allclose(joined.probabilidade,joined.p,rtol=1e-9,atol=1e-9): return False,'probabilidades não reproduzidas'
        if not np.allclose(expected.p,native.predict_proba(model.prepared(val['X']))[:,1],rtol=1e-9,atol=1e-9): return False,'modelo nativo não reproduz pipeline'
        return True,'verificado'
    except Exception as exc: return False,f'erro de validação: {exc!r}'


def locate(item,data,hashes,fold_hash):
    directory=MODELS/GROUPS[item['scenario']]/item['id']
    failures=[]
    for folder in sorted(directory.glob('run_*'),reverse=True):
        ok,reason=validate_saved(folder,item['scenario'],item['config'],data,hashes,fold_hash)
        if ok: return str(folder),reason
        failures.append(f'{folder.name}: {reason}')
    return None,'; '.join(failures) if failures else 'sem execução concluída'


def run(only_ids=None,max_new=None,audit_only=False):
    data,hashes=load_scenarios(); planned=plan()
    existing=load_state()
    if existing is not None:
        state=existing; previous={x['id']:x for x in state['items']}
        items=[]
        for item in planned:
            old=previous.get(item['id'])
            if old and old.get('config')==item['config']: item.update(old)
            if item['status']=='em_execucao': item.update(status='pendente',observacao='Retomada após interrupção.')
            items.append(item)
    else: items=planned
    state={'versao':1,'hashes_dados':hashes,'updated_utc':datetime.now(timezone.utc).isoformat(),'items':items}
    if only_ids:
        missing=set(only_ids)-{x['id'] for x in items}
        if missing: raise ValueError(f'Configurações inexistentes: {sorted(missing)}')
    new_count=0
    for item in items:
        if only_ids and item['id'] not in only_ids: continue
        scenario=item['scenario']; foldpath=FOLDS/f'folds_{scenario}.csv'; fold_hash=sha256(foldpath)
        found,reason=locate(item,data,hashes,fold_hash)
        if found:
            item.update(status='concluido',artefato=found,observacao=reason); write_state(state); print('VALIDADO',item['id'],flush=True); continue
        item.update(status='pendente',observacao=reason)
        if audit_only: write_state(state); continue
        if max_new is not None and new_count>=max_new: write_state(state); continue
        item.update(status='em_execucao',inicio_utc=datetime.now(timezone.utc).isoformat(),tentativas=item.get('tentativas',0)+1)
        write_state(state); start=time.perf_counter()
        try:
            folds=fold_indices(data[scenario]['treino']['ids'],scenario,foldpath)
            result=experiment(scenario,item['name'],item['config'],data,hashes,folds,fold_hash,allow_reuse=False)
            ok,reason=validate_saved(result,scenario,item['config'],data,hashes,fold_hash)
            if not ok: raise RuntimeError('Artefato não passou na verificação: '+reason)
            item.update(status='concluido',artefato=str(result),observacao=reason)
            from .catboost_notebook_progress import sync
            sync()
            new_count+=1
        except KeyboardInterrupt:
            item.update(status='pendente',observacao='Interrompido; será reexecutado ao retomar.')
            raise
        except Exception as exc:
            item.update(status='falhou',observacao=repr(exc))
            atomic_append({'experiment_id':item['id'],'scenario':scenario,'algorithm':'CatBoostClassifier',
                           'config':json.dumps(item['config'],ensure_ascii=False),'status':'falhou',
                           'manifest_sha256':hashes['manifest_sha256'],'created_utc':datetime.now(timezone.utc).isoformat()})
            raise
        finally:
            item['tempo_ultima_tentativa_segundos']=round(time.perf_counter()-start,2)
            state['updated_utc']=datetime.now(timezone.utc).isoformat(); write_state(state)
    write_state(state)
    print('FILA',pd.Series([x['status'] for x in items]).value_counts().to_dict(),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--only',nargs='+'); parser.add_argument('--max-new',type=int); parser.add_argument('--audit-only',action='store_true')
    args=parser.parse_args(); run(args.only,args.max_new,args.audit_only)
