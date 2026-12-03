"""SHAP de árvores no treino: somente figuras e médias agregadas são persistidas."""
import argparse
import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy import sparse
from src.data_loader import ROOT
from .data_preparation import load_scenarios
from .experiment_tracker import registry


def run(model_id,sample=50):
    df=registry(); r=df[(df.experiment_id==model_id)&(df.algorithm=='RandomForestClassifier')&(df.status=='concluido')].iloc[-1]
    data,_=load_scenarios(); train=data[r.scenario]['treino']; model=joblib.load(r.model_path); y=np.asarray(train['y']); rng=np.random.RandomState(42)
    indices=[]
    for cls in (0,1):
        ix=np.flatnonzero(y==cls); n=max(1,round(min(sample,len(y))*len(ix)/len(y))); indices.extend(rng.choice(ix,min(n,len(ix)),replace=False))
    matrix=model.prepared(train['X'].iloc[indices]); matrix=(matrix.toarray() if sparse.issparse(matrix) else np.asarray(matrix)).astype(np.float32)
    eligible=np.setdiff1d(np.arange(len(y)),indices); bg_ix=rng.choice(eligible,min(20,len(eligible)),replace=False)
    background=model.prepared(train['X'].iloc[bg_ix]); background=(background.toarray() if sparse.issparse(background) else np.asarray(background)).astype(np.float32)
    names=np.array(model.matrix_.get_feature_names_out())
    if hasattr(model,'selector_'): names=names[model.selector_.get_support()]
    # Interventional oferece aditividade verificável neste ambiente; referência exclusivamente do treino.
    explainer=shap.TreeExplainer(model.model_,data=background,feature_perturbation='interventional',model_output='probability')
    values=np.asarray(explainer.shap_values(matrix)); values=values[:,:,1] if values.ndim==3 else values
    expected=float(np.asarray(explainer.expected_value).ravel()[-1]); predicted=model.model_.predict_proba(matrix)[:,1]
    valid=np.isclose(expected+values.sum(axis=1),predicted,rtol=1e-5,atol=1e-6)
    failed=int((~valid).sum())
    if valid.mean()<.9: raise ValueError(f'SHAP não reconstrói probabilidades em {failed} de {len(valid)} registros')
    # Exclui observações incompatíveis de todas as figuras; não mascara erros de aditividade.
    matrix=matrix[valid]; values=values[valid]
    ranking=pd.DataFrame({'atributo_codificado':names,'shap_absoluto_medio':np.abs(values).mean(axis=0)}).sort_values('shap_absoluto_medio',ascending=False)
    dest=ROOT/'reports/experiments/random_forest/shap'/model_id; dest.mkdir(parents=True,exist_ok=True); ranking.to_csv(dest/'importancia_agregada.csv',index=False)
    figdir=ROOT/'reports/figures/random_forest'; figdir.mkdir(parents=True,exist_ok=True)
    shap.summary_plot(values,matrix,feature_names=names.tolist(),show=False,max_display=12,plot_size=(10,6)); plt.tight_layout(); plt.savefig(figdir/f'shap_beeswarm_{model_id}.png',dpi=140,bbox_inches='tight'); plt.close()
    top=int(np.abs(values).mean(axis=0).argmax()); shap.dependence_plot(top,values,matrix,feature_names=names.tolist(),interaction_index=None,show=False); plt.tight_layout(); plt.savefig(figdir/f'shap_dependencia_{model_id}.png',dpi=140,bbox_inches='tight'); plt.close()
    meta={'modelo':model_id,'amostra_treino':len(matrix),'excluidos_por_aditividade':failed,'referencia_treino':len(bg_ix),'versao_shap':shap.__version__,'classe':1,'escala':'probabilidade de classe 1; aditividade verificada','aviso':'SHAP interventional usa referência do treino, pode criar combinações irreais de atributos correlacionados; pontos não contêm identificadores. Associação não implica causalidade.'}
    (dest/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf8'); print('SHAP agregado:',model_id,'n=',len(matrix),'excluídos=',failed,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--model-id',required=True); p.add_argument('--sample',type=int,default=50); a=p.parse_args(); run(a.model_id,a.sample)
