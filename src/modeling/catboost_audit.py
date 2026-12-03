"""Confere manifesto, folds e reutilização das referências Dummy sem alterar LR."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from src.data_loader import ROOT
from .data_preparation import load_scenarios
from .catboost_model import fold_indices, sha256
from .experiment_tracker import registry


def run():
    data,hashes=load_scenarios(); reg=registry(); out={}
    fold_dir=ROOT/'reports/experiments/logistic_regression'
    b=pd.read_csv(fold_dir/'folds_B.csv').sort_values('id_cliente').reset_index(drop=True)
    c=pd.read_csv(fold_dir/'folds_C.csv').sort_values('id_cliente').reset_index(drop=True)
    if not b.equals(c): raise ValueError('Folds B e C não coincidem')
    if not data['B']['validacao']['ids'].equals(data['C']['validacao']['ids']): raise ValueError('Validação B e C desalinhada')
    for s in 'ABC':
        for part in ('treino','validacao'):
            columns=set(data[s][part]['X'].columns)
            if columns & {'id_cliente','id_pedido','inadimplente','particao'}: raise ValueError(f'{s}/{part}: ID ou alvo nas entradas')
            if s in ('A','B') and any(c.startswith(('qtd_pedidos','faixa_atraso','faixa_valor','proporcao_atraso','__atraso','__valor')) for c in columns):
                raise ValueError(f'{s}/{part}: atributo comportamental indevido')
        f=fold_dir/f'folds_{s}.csv'; fold_indices(data[s]['treino']['ids'],s,f)
        rows=reg[(reg.experiment_id==f'{s}_D00_prior') & (reg.status=='concluido')]
        if rows.empty: raise ValueError(f'Dummy ausente: {s}')
        path=Path(rows.iloc[-1].model_path); meta=json.loads((path.parent/'metadata.json').read_text(encoding='utf-8'))
        if meta.get('hashes')!=hashes: raise ValueError(f'Dummy {s} não é compatível com hashes dos dados e manifesto')
        out[s]={'dummy_reutilizado':str(path),'fold_sha256':sha256(f),'n_treino':len(data[s]['treino']['y']),'n_validacao':len(data[s]['validacao']['y'])}
    folder=ROOT/'reports/experiments/catboost'; folder.mkdir(parents=True,exist_ok=True)
    (folder/'auditoria_e_referencias_dummy.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Manifesto, folds e três referências Dummy verificados.')


def verify_saved(scenario,path):
    data,_=load_scenarios(); v=data[scenario]['validacao']; p=Path(path)
    model=joblib.load(p/'pipeline.joblib'); expected=pd.read_csv(p/'validacao_probabilidades.csv')
    probabilities=model.predict_proba(v['X'])[:,1]
    np.testing.assert_allclose(expected.probabilidade.to_numpy(),probabilities,rtol=1e-10,atol=1e-10)
    native=CatBoostClassifier(); native.load_model(str(p/'model.cbm'))
    np.testing.assert_allclose(probabilities,native.predict_proba(model.prepared(v['X']))[:,1],rtol=1e-10,atol=1e-10)
    return True


if __name__=='__main__': run()
