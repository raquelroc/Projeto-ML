"""CatBoost com reconstrução de atributos e preparação treináveis por fold."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import OneHotEncoder
from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from src.modeling.pipelines import FoldFeatures
from src.model_preparation import CATEGORICAL_COLUMNS

MISSING = '__AUSENTE__'
RARE = '__RARO__'
UNKNOWN = '__DESCONHECIDA__'


def select_features(df, group):
    """Ablações por nomes e linhagem; as listas auxiliares já foram processadas."""
    result=df.copy()
    if group == 'sem_atraso':
        forbidden=('atraso','atrasad','pagamentos_em_dia','pedidos_em_dia','pedidos_classificaveis')
        result=result.drop(columns=[c for c in result if any(x in c for x in forbidden)])
    elif group == 'sem_digital':
        result=result.drop(columns=[c for c in result if 'ifood' in c or 'google' in c])
    elif group == 'sem_credores':
        result=result.drop(columns=[c for c in result if 'credores' in c])
    elif group == 'reduzido':
        excl=['cnae_subclasse','info_google_website_disponivel','disponivel_google_maps_tem_website','disponivel_ifood_contagem_avaliacoes','disponivel_google_maps_avaliacao']
        result=result.drop(columns=[c for c in excl if c in result])
    elif group not in ('todas',None): raise ValueError(f'Grupo desconhecido: {group}')
    return result


class NativePreparer:
    """Categorias textuais; política de raras é aprendida apenas no fit."""
    def __init__(self, representation='native', min_frequency=None, feature_set='todas'):
        self.representation=representation; self.min_frequency=min_frequency; self.feature_set=feature_set
    def fit(self, X):
        X=select_features(X,self.feature_set)
        self.columns_=list(X.columns)
        self.categoricals_=[c for c in self.columns_ if c in CATEGORICAL_COLUMNS or c.startswith('faixa_') or not pd.api.types.is_numeric_dtype(X[c])]
        self.numeric_=[c for c in self.columns_ if c not in self.categoricals_]
        self.known_={}; self.frequent_={}; self.rare_counts_={}
        for col in self.categoricals_:
            s=X[col].astype('string').fillna(MISSING); counts=s.value_counts()
            self.known_[col]=set(counts.index)
            self.frequent_[col]=set(counts[counts >= (self.min_frequency or 1)].index) | {MISSING}
            self.rare_counts_[col]=int(sum(v not in self.frequent_[col] for v in counts.index))
        if self.representation=='onehot':
            cat=self._categorical(X)
            self.encoder_=OneHotEncoder(handle_unknown='ignore',sparse_output=True).fit(cat)
        elif self.representation!='native': raise ValueError('Representação desconhecida')
        return self
    def _categorical(self, X):
        out=pd.DataFrame(index=X.index)
        for col in self.categoricals_:
            s=X[col].astype('string').fillna(MISSING)
            # Ausência é distinta de categoria nova e de categoria conhecida rara.
            out[col]=s.map(lambda v: MISSING if v==MISSING else (UNKNOWN if v not in self.known_[col] else (v if v in self.frequent_[col] else RARE))).astype(str)
        return out
    def transform(self,X):
        from scipy.sparse import csr_matrix, hstack
        X=select_features(X,self.feature_set).reindex(columns=self.columns_)
        categorical=self._categorical(X)
        numeric=X[self.numeric_].apply(pd.to_numeric,errors='coerce').astype(float)
        if self.representation=='onehot':
            return hstack([csr_matrix(numeric.to_numpy()),self.encoder_.transform(categorical)],format='csr')
        # Ordem estável e nomes preservados. CatBoost aceita NaN apenas nas numéricas.
        out=pd.concat([numeric,categorical],axis=1)
        return out[self.columns_]


class CatPipeline(ClassifierMixin, BaseEstimator):
    def __init__(self, config=None): self.config=config
    def fit(self, X, y):
        from catboost import CatBoostClassifier
        cfg={} if self.config is None else self.config
        self.builder_=FoldFeatures().fit(X,y)
        features=self.builder_.transform(X)
        self.preparer_=NativePreparer(cfg.get('representation','native'),cfg.get('min_frequency'),cfg.get('feature_set','todas')).fit(features)
        matrix=self.preparer_.transform(features); labels=np.asarray(y)
        sampler=None
        if cfg.get('sampling')=='over': sampler=RandomOverSampler(sampling_strategy=cfg['ratio'],random_state=42)
        if cfg.get('sampling')=='under': sampler=RandomUnderSampler(sampling_strategy=cfg['ratio'],random_state=42)
        self.original_class_counts_=np.bincount(labels,minlength=2).tolist()
        if sampler is not None: matrix,labels=sampler.fit_resample(matrix,labels)
        self.resampled_class_counts_=np.bincount(labels,minlength=2).tolist()
        params={'iterations':500,'depth':6,'learning_rate':.03,'l2_leaf_reg':3,'loss_function':'Logloss','eval_metric':'AUC','random_seed':42,'task_type':'CPU','verbose':False,'allow_writing_files':False,'thread_count':2}
        params.update(cfg.get('cat_params',{}))
        self.model_=CatBoostClassifier(**params)
        cat=self.preparer_.categoricals_ if self.preparer_.representation=='native' else None
        self.model_.fit(matrix,labels,cat_features=cat)
        self.classes_=np.array([0,1]); self.tree_count_=self.model_.tree_count_
        return self
    def predict_proba(self, X): return self.model_.predict_proba(self.preparer_.transform(self.builder_.transform(X)))
    def predict(self,X): return (self.predict_proba(X)[:,1]>=.5).astype(int)
    def prepared(self,X): return self.preparer_.transform(self.builder_.transform(X))


def fold_indices(ids, scenario, path):
    mapping=pd.read_csv(path)
    if mapping.id_cliente.duplicated().any() or set(mapping.id_cliente)!=set(ids) or set(mapping.fold_validacao)!={1,2,3,4,5}:
        raise ValueError(f'Folds {scenario} incompatíveis com treino')
    assignments=pd.Series(ids).map(mapping.set_index('id_cliente').fold_validacao)
    return [(np.flatnonzero(assignments.to_numpy()!=i),np.flatnonzero(assignments.to_numpy()==i)) for i in range(1,6)]


def sha256(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
