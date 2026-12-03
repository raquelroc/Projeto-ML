"""Escolhe limiares no treino OOF e aplica-os à validação, sem retreino."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .evaluation import evaluate
from .experiment_tracker import registry
from .data_preparation import load_scenarios
from .catboost_model import sha256
from .catboost_queue import FOLDS, validate_saved
from src.data_loader import ROOT


def escolher_limiares(grid):
    thresholds={name:float(grid.loc[grid[col].idxmax(),'threshold']) for name,col in [('f1','f1'),('f2','f2'),('balanced_accuracy','balanced_accuracy')]}
    for target in (.7,.8):
        possible=grid[grid.recall>=target]; thresholds[f'recall_{target}']=float(possible.threshold.max()) if len(possible) else None
    for target in (.5,.6):
        possible=grid[grid.precision>=target].sort_values(['recall','threshold'],ascending=[False,False])
        thresholds[f'precision_{target}']=float(possible.iloc[0].threshold) if len(possible) else None
    return thresholds


def run(scenario,model_id):
    reg=registry(); rows=reg[(reg.scenario==scenario)&(reg.experiment_id==model_id)&(reg.algorithm=='CatBoostClassifier')&(reg.status=='concluido')]
    if rows.empty: raise ValueError('Modelo não calibrado concluído não encontrado')
    row=rows.iloc[-1]; folder=Path(row.model_path).parent
    data,hashes=load_scenarios(); meta=json.loads((folder/'metadata.json').read_text(encoding='utf-8'))
    ok,reason=validate_saved(folder,scenario,meta['signature']['config'],data,hashes,sha256(FOLDS/f'folds_{scenario}.csv'))
    if not ok: raise ValueError('Modelo incompatível: '+reason)
    train=pd.read_csv(folder/'treino_probabilidades_oof.csv'); val=pd.read_csv(folder/'validacao_probabilidades.csv')
    grid=pd.DataFrame([evaluate(train.alvo,train.probabilidade_oof,float(t)) for t in np.linspace(.05,.95,91)])
    thresholds=escolher_limiares(grid)
    result={'modelo':str(row.model_path),'thresholds_treino_oof':thresholds,
            'validacao':{k:evaluate(val.alvo,val.probabilidade,t) for k,t in thresholds.items() if t is not None},
            'aviso':'OOF pode não ser totalmente aninhado em relação à seleção do modelo; nenhum limiar é política de crédito.'}
    base=ROOT/'reports/experiments/catboost/thresholds'/scenario/model_id; base.mkdir(parents=True,exist_ok=True); i=1
    while (base/f'run_{i:03d}').exists(): i+=1
    dest=base/f'run_{i:03d}'; dest.mkdir(); grid.to_csv(dest/'treino_oof.csv',index=False)
    (dest/'thresholds.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(9,5))
    for col,label in [('precision','Precisão'),('recall','Recall'),('f1','F1'),('f2','F2'),('specificity','Especificidade')]: ax.plot(grid.threshold,grid[col],label=label)
    ax.set(xlabel='Limiar',ylabel='Métrica OOF de treino',title=f'Trade-offs de limiar — {model_id}'); ax.legend(); fig.tight_layout(); fig.savefig(dest/'thresholds.png',dpi=130); plt.close(fig)
    print('Thresholds congelados e avaliados na validação:',dest)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--scenario',choices=['A','B','C'],required=True); parser.add_argument('--model-id',required=True); a=parser.parse_args(); run(a.scenario,a.model_id)
