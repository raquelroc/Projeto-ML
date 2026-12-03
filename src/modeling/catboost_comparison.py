"""Comparações preliminares pareadas exclusivamente na validação."""
import json
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from src.data_loader import ROOT
from .data_preparation import load_scenarios
from .evaluation import evaluate
from .experiment_tracker import registry


def get_row(r, experiment):
    rows=r[(r.experiment_id==experiment)&(r.status=='concluido')]
    return rows.iloc[-1] if len(rows) else None


def run(n_bootstrap=1000):
    data,_=load_scenarios(); reg=registry(); out={'bootstrap_repeticoes':n_bootstrap,'aviso':'Comparação retrospectiva, condicionada às configurações selecionadas; não demonstra causalidade nem validade prospectiva.'}
    a=get_row(reg,'A_CB01_baseline_native')
    if a is None: raise ValueError('Baseline A ausente')
    model=joblib.load(a.model_path); b=data['B']['validacao']; probabilities=model.predict_proba(b['X'])[:,1]
    out['A_aplicado_B']={'n':len(b['y']),'metricas':evaluate(b['y'],probabilities),'modelo':str(a.model_path)}
    base=ROOT/'reports/experiments/catboost/comparacoes'; base.mkdir(parents=True,exist_ok=True); version=1
    while (base/f'run_{version:03d}').exists(): version+=1
    dest=base/f'run_{version:03d}'; dest.mkdir()
    pd.DataFrame({'id_cliente':b['ids'],'alvo':b['y'],'probabilidade':probabilities}).to_csv(dest/'A_sobre_B_validacao.csv',index=False)
    items={}
    for scenario,ident in [('B','B_CB01_baseline_native'),('C','C_CB01_baseline_native'),('C_sem_atraso','C_CB15_sem_atraso')]:
        row=get_row(reg,ident)
        if row is None: continue
        df=pd.read_csv(Path(row.model_path).parent/'validacao_probabilidades.csv').sort_values('id_cliente').reset_index(drop=True)
        items[scenario]=df; out[scenario]={'n':len(df),'metricas':evaluate(df.alvo,df.probabilidade),'modelo':str(row.model_path)}
    if 'B' in items and 'C' in items:
        bdf,cdf=items['B'],items['C']
        if not bdf[['id_cliente','alvo']].equals(cdf[['id_cliente','alvo']]): raise ValueError('Populações de validação B e C não coincidem')
        indices=[np.flatnonzero(bdf.alvo.to_numpy()==v) for v in (0,1)]; rng=np.random.RandomState(42); diffs=[]
        for _ in range(n_bootstrap):
            sel=np.concatenate([rng.choice(x,len(x),replace=True) for x in indices]); labels=bdf.alvo.iloc[sel]
            diffs.append(roc_auc_score(labels,cdf.probabilidade.iloc[sel])-roc_auc_score(labels,bdf.probabilidade.iloc[sel]))
        out['C_menos_B']={'diferenca_auc':out['C']['metricas']['roc_auc']-out['B']['metricas']['roc_auc'],'ic95_percentil':np.percentile(diffs,[2.5,97.5]).tolist()}
    if 'C' in items and 'C_sem_atraso' in items:
        completo,sem=items['C'],items['C_sem_atraso']
        if not completo[['id_cliente','alvo']].equals(sem[['id_cliente','alvo']]): raise ValueError('Validações comportamentais não coincidem')
        indices=[np.flatnonzero(completo.alvo.to_numpy()==v) for v in (0,1)]; rng=np.random.RandomState(42); diffs=[]
        for _ in range(n_bootstrap):
            sel=np.concatenate([rng.choice(x,len(x),replace=True) for x in indices]); labels=completo.alvo.iloc[sel]
            diffs.append(roc_auc_score(labels,completo.probabilidade.iloc[sel])-roc_auc_score(labels,sem.probabilidade.iloc[sel]))
        out['C_completo_menos_sem_atraso']={'diferenca_auc':out['C']['metricas']['roc_auc']-out['C_sem_atraso']['metricas']['roc_auc'],'ic95_percentil':np.percentile(diffs,[2.5,97.5]).tolist()}
    if 'B' in items and 'C_sem_atraso' in items:
        bdf,sem=items['B'],items['C_sem_atraso']
        if not bdf[['id_cliente','alvo']].equals(sem[['id_cliente','alvo']]): raise ValueError('Validações B e C sem atrasos não coincidem')
        indices=[np.flatnonzero(bdf.alvo.to_numpy()==v) for v in (0,1)]; rng=np.random.RandomState(42); diffs=[]
        for _ in range(n_bootstrap):
            sel=np.concatenate([rng.choice(x,len(x),replace=True) for x in indices]); labels=bdf.alvo.iloc[sel]
            diffs.append(roc_auc_score(labels,sem.probabilidade.iloc[sel])-roc_auc_score(labels,bdf.probabilidade.iloc[sel]))
        out['C_sem_atraso_menos_B']={'diferenca_auc':out['C_sem_atraso']['metricas']['roc_auc']-out['B']['metricas']['roc_auc'],'ic95_percentil':np.percentile(diffs,[2.5,97.5]).tolist()}
    (dest/'comparacao.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Comparação de validação:',dest)


if __name__=='__main__': run()
