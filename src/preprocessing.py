import ast
import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

PADRAO = re.compile(r'^\s*([\[(])\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*([\])])\s*$')
PLATFORM_INTERVALS = ['ifood_contagem_avaliacoes','google_maps_avaliacao','google_maps_contagem_avaliacoes']
CLIENT_INTERVALS = ['capital_social','idade_cnpj'] + PLATFORM_INTERVALS
PLATFORM = PLATFORM_INTERVALS + ['ifood_faixa_preco','google_maps_tem_website']


def parse_interval(value):
    if pd.isna(value): return None
    m = PADRAO.fullmatch(str(value))
    if not m or float(m[2]) >= float(m[3]): return None
    return m[1], m[2], m[3], m[4]


def normalize_interval(value):
    if pd.isna(value): return pd.NA
    p = parse_interval(value)
    if p is None: raise ValueError(f'Intervalo inválido: {value!r}')
    return f'{p[0]}{p[1]}, {p[2]}{p[3]}'


def interval_key(value):
    p = parse_interval(value)
    if p is None: raise ValueError(f'Intervalo inválido para ordenação: {value!r}')
    return (float(p[1]), float(p[2]), p[0] == '(', p[3] == ']')


def classify_delay(value):
    if pd.isna(value): return pd.NA
    p = parse_interval(value)
    if p is None: return pd.NA
    low, high = float(p[1]), float(p[2])
    if high <= 0: return 0
    if low > 0 or (low == 0 and p[0] == '('): return 1
    return pd.NA


def parse_creditors(value):
    if isinstance(value, (list, tuple)): return [str(x).strip() for x in value if str(x).strip()]
    if pd.isna(value) or not str(value).strip(): return []
    text = str(value).strip()
    if text.startswith('['):
        try: parsed = ast.literal_eval(text)
        except (SyntaxError, ValueError) as exc: raise ValueError('Lista de credores inválida') from exc
        if not isinstance(parsed, (list, tuple)) or not all(isinstance(x, str) for x in parsed): raise ValueError('Lista de credores deve conter textos')
        return [x.strip() for x in parsed if x.strip()]
    return [x.strip() for x in text.split(',') if x.strip()]


def clean_text(df):
    df = df.copy()
    for c in df.select_dtypes(include=['object', 'string']).columns:
        df[c] = df[c].map(lambda x: x.strip() if isinstance(x, str) else x).replace('', pd.NA)
    return df


def preprocess(clientes, pedidos):
    c, p = clean_text(clientes), clean_text(pedidos)
    c['cnae_codigo'] = c.cnae_codigo.astype('string')
    for col in CLIENT_INTERVALS: c[col] = c[col].map(normalize_interval).astype('string')
    for col in ['valor','atraso']: p[col] = p[col].map(normalize_interval).astype('string')
    c['info_ifood_disponivel'] = c[['ifood_contagem_avaliacoes','ifood_faixa_preco']].notna().any(axis=1).astype(int)
    c['info_google_disponivel'] = c[['google_maps_avaliacao','google_maps_contagem_avaliacoes','google_maps_tem_website']].notna().any(axis=1).astype(int)
    for col, novo in [('ifood_contagem_avaliacoes','info_ifood_avaliacoes_disponivel'),('google_maps_avaliacao','info_google_avaliacao_disponivel'),('google_maps_tem_website','info_google_website_disponivel')]: c[novo] = c[col].notna().astype(int)
    for col in PLATFORM: c['disponivel_' + col] = c[col].notna().astype(int)
    for col in PLATFORM_INTERVALS + ['ifood_faixa_preco']: c[col] = c[col].astype('string').fillna('0')
    c['google_maps_tem_website'] = pd.to_numeric(c.google_maps_tem_website, errors='raise').astype('Float64').fillna(0).astype(int)
    c['serasa_credores_ausente_original'] = c.serasa_credores.isna().astype(int)
    c['serasa_credores'] = c.serasa_credores.map(parse_creditors)
    p['data_entrega'] = pd.to_datetime(p.data_entrega, errors='coerce')
    p['pedido_atrasado'] = p.atraso.map(classify_delay).astype('Int64')
    return c, p


class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    """Agrupamento nominal opcional; ajuste somente no treino/fold."""
    def __init__(self, min_count=10): self.min_count = min_count
    def fit(self, X, y=None):
        X = pd.DataFrame(X); self.columns_ = list(X.columns)
        self.frequent_ = {c: set(X[c].dropna().astype(str).value_counts().loc[lambda s: s >= self.min_count].index) for c in self.columns_}
        return self
    def transform(self, X):
        X = pd.DataFrame(X, columns=self.columns_).copy()
        for c in self.columns_: X[c] = X[c].map(lambda x: x if pd.isna(x) or str(x) in self.frequent_[c] else '__OUTROS__')
        return X
