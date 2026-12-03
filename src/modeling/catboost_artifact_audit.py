"""Acrescenta auditoria complementar sem modificar metadados históricos."""
import json
from pathlib import Path
import joblib
from .data_preparation import load_scenarios
from .experiment_tracker import registry


def run():
    data,_=load_scenarios(); r=registry(); r=r[(r.algorithm=='CatBoostClassifier')&(r.status=='concluido')]
    for _,item in r.iterrows():
        folder=Path(item.model_path).parent; model=joblib.load(item.model_path); prep=model.preparer_
        names=prep.numeric_+prep.encoder_.get_feature_names_out(prep.categoricals_).tolist() if prep.representation=='onehot' else prep.columns_
        # Reproduz apenas as features do treino; não calcula previsões ou métricas de teste.
        raw=data[item.scenario]['treino']['X']; selected=model.input_data(raw) if hasattr(model,'input_data') else raw
        before=set(model.builder_.transform(selected).columns)
        excluded=(set(raw.columns)-set(selected.columns)) | (before-set(prep.columns_))
        audit={'representacao':prep.representation,'n_entradas':len(prep.columns_),'n_apos_representacao':len(names),'n_categoricas_originais':len(prep.categoricals_), 'atributos_excluidos':sorted(excluded), 'observacao':'Auditoria complementar; metadados e modelo originais preservados.'}
        p=folder/'auditoria_suplementar.json'
        if not p.exists(): p.write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
        q=folder/'feature_names_encoded.json'
        if not q.exists(): q.write_text(json.dumps(names,ensure_ascii=False,indent=2),encoding='utf-8')
        print(item.experiment_id,'entradas',len(prep.columns_),'dimensão',len(names),'excluídas',len(audit['atributos_excluidos']))


if __name__=='__main__': run()
