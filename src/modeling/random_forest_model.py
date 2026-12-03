"""Random Forest: transformações e vocabulários aprendidos em cada treino."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, TargetEncoder
from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from .pipelines import FoldFeatures
from .catboost_model import select_features
from src.model_preparation import CATEGORICAL_COLUMNS, CategoryText


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """A frequência de categorias novas é zero; a ausência é categoria própria."""
    def fit(self,X,y=None):
        X=pd.DataFrame(X); self.maps_=[X.iloc[:,i].value_counts(normalize=True).to_dict() for i in range(X.shape[1])]; return self
    def transform(self,X):
        X=pd.DataFrame(X); return np.column_stack([X.iloc[:,i].map(self.maps_[i]).fillna(0).to_numpy(float) for i in range(X.shape[1])])
    def get_feature_names_out(self,input_features=None): return np.asarray(input_features,dtype=object)


class ForestPipeline(ClassifierMixin,BaseEstimator):
    def __init__(self,config=None): self.config=config
    def fit(self,X,y):
        cfg=self.config or {}; y=np.asarray(y)
        self.builder_=FoldFeatures().fit(X,y)
        frame=select_features(self.builder_.transform(X),cfg.get('feature_set','todas'))
        self.columns_=list(frame.columns)
        self.categorical_=[c for c in frame if c in CATEGORICAL_COLUMNS or c.startswith('faixa_') or not pd.api.types.is_numeric_dtype(frame[c])]
        self.numeric_=[c for c in frame if c not in self.categorical_]
        representation=cfg.get('representation','onehot')
        if representation=='onehot': encoder=OneHotEncoder(handle_unknown='ignore',min_frequency=cfg.get('min_frequency'),sparse_output=True)
        elif representation=='frequency': encoder=FrequencyEncoder()
        elif representation=='target': encoder=TargetEncoder(target_type='binary',smooth='auto',cv=5,shuffle=True,random_state=42)
        else: raise ValueError('Representação desconhecida: '+representation)
        self.matrix_=ColumnTransformer([('numericas',SimpleImputer(strategy='median',keep_empty_features=True),self.numeric_),('categoricas',Pipeline([('text',CategoryText()),('encode',encoder)]),self.categorical_)],sparse_threshold=1.0)
        # fit_transform de TargetEncoder aplica cross-fitting ao próprio treino.
        matrix=self.matrix_.fit_transform(frame,y)
        self.original_class_counts_=np.bincount(y,minlength=2).tolist()
        if cfg.get('sampling')=='over': matrix,y=RandomOverSampler(sampling_strategy=cfg.get('ratio',.75),random_state=42).fit_resample(matrix,y)
        elif cfg.get('sampling')=='under': matrix,y=RandomUnderSampler(sampling_strategy=cfg.get('ratio',.75),random_state=42).fit_resample(matrix,y)
        self.resampled_class_counts_=np.bincount(y,minlength=2).tolist()
        params=dict(n_estimators=300,criterion='gini',max_depth=None,min_samples_split=2,min_samples_leaf=1,max_features='sqrt',bootstrap=True,class_weight=None,oob_score=True,random_state=42,n_jobs=2)
        params.update(cfg.get('rf_params',{}))
        if isinstance(params['class_weight'],list): params['class_weight']={0:params['class_weight'][0],1:params['class_weight'][1]}
        if not params['bootstrap']: params.update(oob_score=False,max_samples=None)
        self.model_=RandomForestClassifier(**params).fit(matrix,y)
        self.classes_=self.model_.classes_; self.n_features_=matrix.shape[1]
        return self
    def prepared(self,X):
        frame=select_features(self.builder_.transform(X), (self.config or {}).get('feature_set','todas'))
        return self.matrix_.transform(frame.reindex(columns=self.columns_))
    def predict_proba(self,X): return self.model_.predict_proba(self.prepared(X))
    def predict(self,X): return self.model_.predict(self.prepared(X))
