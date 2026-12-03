"""Tabelas comparativas locais; a contagem de reamostragem usa apenas treino."""
import json
from pathlib import Path
import joblib
import pandas as pd
from .data_preparation import load_scenarios
from .experiment_tracker import registry
from src.data_loader import ROOT


def run():
    data,_=load_scenarios(); all_runs=registry()
    folder=ROOT/'reports/experiments/logistic_regression'; folder.mkdir(parents=True,exist_ok=True)
    for scenario in 'ABC':
        rows=all_runs[(all_runs.scenario==scenario)&(all_runs.algorithm=='LogisticRegression')&all_runs.status.isin(['concluido','ressalva_convergencia'])]
        summary=[]
        for _,r in rows.iterrows():
            modelpath=Path(r.model_path); config=json.loads(r.config); y=data[scenario]['treino']['y']
            original=y.value_counts().sort_index().to_dict(); after=original
            model=joblib.load(modelpath)
            if 'sampling' in model.named_steps:
                after=y.iloc[model.named_steps['sampling'].sample_indices_].value_counts().sort_index().to_dict()
            cv=pd.read_csv(modelpath.parent/'cv_results.csv')
            featurepath=modelpath.parent/'feature_names.json'
            summary.append({'experimento':r.experiment_id, 'configuracao':r.config, 'status':r.status,
                'original_classe_0':original.get(0,0),'original_classe_1':original.get(1,0),
                'apos_classe_0':after.get(0,0),'apos_classe_1':after.get(1,0),
                'features_apos_encoding':len(json.loads(featurepath.read_text(encoding='utf-8'))) if featurepath.exists() else None,
                'cv_roc_auc_media':r.cv_roc_auc_mean,'cv_roc_auc_desvio':r.cv_roc_auc_std,
                'validacao_roc_auc':r.validation_roc_auc,'validacao_average_precision':r.validation_average_precision,
                'validacao_recall':r.validation_recall,'validacao_precision':r.validation_precision,'validacao_f1':r.validation_f1,
                'validacao_brier':r.validation_brier_score,'tempo_cv_segundos':cv.tempo_treino.sum()})
        table=pd.DataFrame(summary)
        table.to_csv(folder/f'comparativo_{scenario}.csv',index=False,encoding='utf-8')
        print(scenario, len(table),'configurações com modelos persistidos')


if __name__=='__main__': run()
