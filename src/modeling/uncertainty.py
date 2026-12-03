"""Bootstrap estratificado na validação; não acessa previsões de teste."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from .experiment_tracker import MODELS
from src.data_loader import ROOT


def run(n_bootstrap=1000):
    path=sorted((MODELS/'champions'/'logistic_regression').glob('run_*/champions.json'))[-1]
    c=json.loads(path.read_text(encoding='utf-8')); rng=np.random.RandomState(42); datasets={}; result={}
    for scenario in 'ABC':
        df=pd.read_csv(Path(c[scenario]['modelo']).parent/'validacao_probabilidades.csv').sort_values('id_cliente').reset_index(drop=True)
        datasets[scenario]=df; indices=[np.flatnonzero(df.alvo.to_numpy()==v) for v in (0,1)]
        values=[]
        for _ in range(n_bootstrap):
            sampled=np.concatenate([rng.choice(idx,len(idx),replace=True) for idx in indices])
            values.append(roc_auc_score(df.alvo.iloc[sampled],df.probabilidade.iloc[sampled]))
        result[scenario]={'auc':roc_auc_score(df.alvo,df.probabilidade),'ic95_percentil':np.percentile(values,[2.5,97.5]).tolist(),'n_bootstrap':n_bootstrap,'n':len(df)}
    b,cc=datasets['B'],datasets['C']
    if not b[['id_cliente','alvo']].equals(cc[['id_cliente','alvo']]): raise ValueError('Validações B e C não coincidem')
    indices=[np.flatnonzero(b.alvo.to_numpy()==v) for v in (0,1)]; differences=[]
    for _ in range(n_bootstrap):
        sample=np.concatenate([rng.choice(idx,len(idx),replace=True) for idx in indices]); y=b.alvo.iloc[sample]
        differences.append(roc_auc_score(y,cc.probabilidade.iloc[sample])-roc_auc_score(y,b.probabilidade.iloc[sample]))
    result['C_menos_B']={'diferenca_auc':result['C']['auc']-result['B']['auc'],'ic95_percentil':np.percentile(differences,[2.5,97.5]).tolist(),'nota':'Comparação pareada na mesma validação retrospectiva; não implica causalidade, validade prospectiva ou ausência de viés de seleção.'}
    out=ROOT/'reports/experiments/logistic_regression/bootstrap_validacao.json'; out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__': run()
