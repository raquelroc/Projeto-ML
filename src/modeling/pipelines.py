"""Vocabulário ajustado por fold e preparação para regressão logística."""
import json
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from src.feature_engineering import slug
from src.model_preparation import CATEGORICAL_COLUMNS, CategoryText
from src.preprocessing import interval_key


class FoldFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, feature_set='all'): self.feature_set = feature_set
    def fit(self, X, y=None):
        self.segments_ = sorted({v for s in X['__credores'] for v in json.loads(s)})
        self.intervals_ = {}
        for col in ('valor','atraso'):
            src='__'+col
            if src in X: self.intervals_[col] = sorted({v for s in X[src] for v in json.loads(s)}, key=interval_key)
        return self
    def transform(self, X):
        X=X.copy()
        cred=X.pop('__credores').map(json.loads)
        derived={}
        for seg in self.segments_: derived['credores_qtd_'+slug(seg)]=cred.map(lambda x:x.count(seg))
        known=set(self.segments_)
        derived['credores_qtd_segmentos_desconhecidos']=cred.map(lambda x:sum(v not in known for v in x))
        for col, vocabulary in self.intervals_.items():
            lists=X.pop('__'+col).map(json.loads)
            for cat in vocabulary: derived[f'proporcao_faixa_{col}_{slug(cat)}']=lists.map(lambda x: x.count(cat)/len(x) if x else np.nan)
            known=set(vocabulary)
            derived[f'proporcao_faixa_{col}_desconhecida_treino']=lists.map(lambda x:sum(v not in known for v in x)/len(x) if x else np.nan)
        X=pd.concat([X, pd.DataFrame(derived,index=X.index)],axis=1)
        if self.feature_set == 'reduced':
            X=X.drop(columns=[c for c in ['cnae_subclasse','info_google_website_disponivel','disponivel_google_maps_tem_website','disponivel_ifood_contagem_avaliacoes','disponivel_google_maps_avaliacao'] if c in X])
        if self.feature_set == 'no_digital':
            X=X.drop(columns=[c for c in X if any(x in c for x in ('ifood','google'))])
        if self.feature_set == 'no_creditors':
            X=X.drop(columns=[c for c in X if 'credores' in c])
        return X


class ModelMatrix(BaseEstimator, TransformerMixin):
    def __init__(self, min_frequency=None): self.min_frequency=min_frequency
    def fit(self, X, y=None):
        cats=[c for c in X if c in CATEGORICAL_COLUMNS or c.startswith('faixa_') or not pd.api.types.is_numeric_dtype(X[c])]
        num=[c for c in X if c not in cats]
        binary=[c for c in num if set(pd.to_numeric(X[c],errors='coerce').dropna().unique()).issubset({0,1}) and X[c].notna().any()]
        numeric=[c for c in num if c not in binary]
        self.transformer_=ColumnTransformer([
            ('quantitativas',Pipeline([('impute',SimpleImputer(strategy='median',keep_empty_features=True)),('scale',StandardScaler())]),numeric),
            ('binarias',SimpleImputer(strategy='most_frequent',keep_empty_features=True),binary),
            ('categoricas',Pipeline([('text',CategoryText()),('onehot',OneHotEncoder(handle_unknown='ignore',min_frequency=self.min_frequency))]),cats)], sparse_threshold=1.0)
        self.transformer_.fit(X,y)
        return self
    def transform(self,X): return self.transformer_.transform(X)
    def get_feature_names_out(self): return self.transformer_.get_feature_names_out()


class WoEMatrix(BaseEstimator, TransformerMixin):
    """WoE supervisionado por fold com quantis numéricos e suavização de 0,5."""
    def __init__(self, min_count=10, min_iv=0.0): self.min_count=min_count; self.min_iv=min_iv
    def _category(self, X, col):
        if col in self.bins_:
            n=pd.to_numeric(X[col],errors='coerce')
            return pd.cut(n, bins=self.bins_[col], include_lowest=True).astype('string').fillna('__AUSENTE__')
        return X[col].astype('string').fillna('__AUSENTE__')
    def fit(self,X,y):
        X=X.reset_index(drop=True); y=np.asarray(y); self.bins_={}; self.maps_={}; self.iv_={}; self.known_={}
        for col in X:
            if pd.api.types.is_numeric_dtype(X[col]) and X[col].nunique(dropna=True)>5:
                vals=pd.to_numeric(X[col],errors='coerce').dropna()
                if len(vals):
                    edges=np.unique(np.nanquantile(vals,[0,.2,.4,.6,.8,1]))
                    if len(edges)>1: edges[0]=-np.inf; edges[-1]=np.inf; self.bins_[col]=edges
            cats=self._category(X,col); counts=cats.value_counts(); common=set(counts[counts>=self.min_count].index)
            self.known_[col]=common
            cats=cats.where(cats.isin(common),'__RARO__')
            table=pd.crosstab(cats,pd.Series(y)).reindex(columns=[0,1],fill_value=0)
            n=len(table); a=(table[0]+.5)/(table[0].sum()+.5*n); b=(table[1]+.5)/(table[1].sum()+.5*n)
            w=np.log(a/b); self.maps_[col]=w.to_dict(); self.iv_[col]=float(((a-b)*w).sum())
        self.selected_=[c for c in X if self.iv_[c]>=self.min_iv]
        if not self.selected_: self.selected_=[max(self.iv_,key=self.iv_.get)]
        return self
    def transform(self,X):
        X=X.reset_index(drop=True); out={}
        for col in self.selected_:
            cats=self._category(X,col); cats=cats.where(cats.isin(self.known_[col]),'__RARO__')
            out[col]=cats.map(self.maps_[col]).fillna(0).astype(float)
        return pd.DataFrame(out).to_numpy()
    def get_feature_names_out(self): return np.array(self.selected_,dtype=object)


def make_pipeline(config):
    options=dict(config)
    matrix=WoEMatrix(min_iv=options.get('min_iv',0.0)) if options.get('woe') else ModelMatrix(options.get('min_frequency'))
    steps=[('features',FoldFeatures(options.get('feature_set','all'))),('matrix',matrix)]
    sampling=options.get('sampling')
    if sampling == 'over': steps.append(('sampling',RandomOverSampler(sampling_strategy=options['ratio'],random_state=42)))
    if sampling == 'under': steps.append(('sampling',RandomUnderSampler(sampling_strategy=options['ratio'],random_state=42)))
    if options.get('dummy'): model=DummyClassifier(strategy='prior')
    else:
        kw={'C':options.get('C',1.0),'solver':options.get('solver','lbfgs'),'max_iter':2000,'random_state':42,'class_weight':options.get('class_weight')}
        penalty=options.get('penalty','l2')
        if penalty == 'elasticnet': kw.update(penalty='elasticnet',l1_ratio=options.get('l1_ratio',.5))
        else: kw['penalty']=penalty
        model=LogisticRegression(**kw)
    steps.append(('model',model))
    return ImbPipeline(steps) if sampling else Pipeline(steps)
