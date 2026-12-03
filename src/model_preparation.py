"""Transformadores para experimentos futuros; nenhum estimador é treinado aqui."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

EXCLUDE = {'id_cliente', 'id_pedido', 'inadimplente', 'particao'}
CATEGORICAL_COLUMNS = {'uf', 'municipio', 'segmento_cliente', 'natureza_juridica', 'fonte_cliente', 'cnae_codigo', 'cnae_divisao', 'cnae_grupo', 'cnae_classe', 'cnae_subclasse', 'capital_social', 'idade_cnpj', 'ifood_contagem_avaliacoes', 'ifood_faixa_preco', 'google_maps_avaliacao', 'google_maps_contagem_avaliacoes'}


def read_feature_dataset(path):
    """Lê CSV preservando códigos CNAE e outras categorias como texto."""
    header = pd.read_csv(path, nrows=0).columns
    cats = [c for c in header if c in CATEGORICAL_COLUMNS or c.startswith('faixa_')]
    return pd.read_csv(path, dtype={c: 'string' for c in cats})


def feature_columns(df):
    cols = [c for c in df.columns if c not in EXCLUDE]
    categorical = [c for c in cols if c in CATEGORICAL_COLUMNS or c.startswith('faixa_') or not pd.api.types.is_numeric_dtype(df[c])]
    numeric = [c for c in cols if c not in categorical]
    return numeric, categorical


class CategoryText(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X):
        return pd.DataFrame(X).astype('string').fillna('__AUSENTE__').astype(str).to_numpy()
    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


class CatBoostPreparation(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.numeric_, self.categorical_ = feature_columns(X)
        return self
    def transform(self, X):
        out = X[self.numeric_ + self.categorical_].copy()
        for c in self.categorical_: out[c] = out[c].astype('string').fillna('__AUSENTE__').astype(str)
        for c in self.numeric_: out[c] = pd.to_numeric(out[c], errors='coerce').astype(float)
        return out


def make_preprocessor(df, algorithm):
    if algorithm == 'catboost': return CatBoostPreparation()
    if algorithm not in ('logistica', 'xgboost'): raise ValueError('Algoritmo desconhecido')
    numeric, categorical = feature_columns(df)
    num_steps = [('imputar', SimpleImputer(strategy='median', keep_empty_features=True))]
    if algorithm == 'logistica': num_steps.append(('escala', StandardScaler()))
    cat_pipe = Pipeline([('texto', CategoryText()), ('onehot', OneHotEncoder(handle_unknown='ignore'))])
    return ColumnTransformer([('numericas', Pipeline(num_steps), numeric), ('categoricas', cat_pipe, categorical)], remainder='drop')
