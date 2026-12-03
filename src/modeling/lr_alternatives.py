"""Referências adicionais à regressão logística, sem alterar campeões anteriores."""
import json
from pathlib import Path
from src.data_loader import ROOT
from .experiment_tracker import registry


def run():
    ids=['A_LR12_woe','B_LR12_woe','C_LR10_l2_001','C_LR12_woe_iv']
    r=registry(); items=[]
    for ident in ids:
        rows=r[(r.experiment_id==ident)&(r.status=='concluido')]
        if rows.empty: raise ValueError(f'Alternativa ausente: {ident}')
        row=rows.iloc[-1]; path=Path(row.model_path)
        if not path.exists(): raise FileNotFoundError(path)
        items.append({'experiment_id':ident,'model_path':str(path),'validation_roc_auc':row.validation_roc_auc,'validation_average_precision':row.validation_average_precision,'validation_brier_score':row.validation_brier_score,'nota':'Referência histórica; não substituir automaticamente o candidato anterior.'})
    base=ROOT/'models/logistic_regression/alternativas_complementares'; base.mkdir(parents=True,exist_ok=True); index=1
    while (base/f'run_{index:03d}').exists(): index+=1
    output=base/f'run_{index:03d}'; output.mkdir(); (output/'manifest.json').write_text(json.dumps(items,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Referências complementares:',output)


if __name__=='__main__': run()
