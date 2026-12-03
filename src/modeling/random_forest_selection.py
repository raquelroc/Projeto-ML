"""Seleção supervisionada por fold, independente da validação externa."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from .random_forest_model import ForestPipeline


class SelectedForestPipeline(ForestPipeline):
    def fit(self,X,y):
        cfg=self.config or {}
        if cfg.get('representation','onehot')!='onehot' or cfg.get('sampling'): raise ValueError('Seleção implementada para One-Hot sem reamostragem')
        super().fit(X,y)
        matrix=ForestPipeline.prepared(self,X)
        count=max(1,int(matrix.shape[1]*cfg['select_fraction']))
        self.selector_=SelectFromModel(RandomForestClassifier(n_estimators=100,random_state=42,n_jobs=2),threshold=-np.inf,max_features=count).fit(matrix,y)
        params=self.model_.get_params(); self.model_=RandomForestClassifier(**params).fit(self.selector_.transform(matrix),np.asarray(y))
        self.classes_=self.model_.classes_; self.n_features_=count
        return self
    def prepared(self,X): return self.selector_.transform(ForestPipeline.prepared(self,X))
