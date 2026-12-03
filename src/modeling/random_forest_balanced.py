"""Variante Balanced Random Forest com subamostragem em cada árvore."""
import numpy as np
from imblearn.ensemble import BalancedRandomForestClassifier
from .random_forest_model import ForestPipeline


class BalancedForestPipeline(ForestPipeline):
    def fit(self,X,y):
        # Reutiliza o preparador One-Hot sem alterar o pipeline histórico dos baselines.
        if (self.config or {}).get('representation','onehot')!='onehot': raise ValueError('Variante balanceada restringida a One-Hot')
        super().fit(X,y)
        self.model_=BalancedRandomForestClassifier(n_estimators=300,sampling_strategy='all',replacement=True,bootstrap=False,max_features='sqrt',random_state=42,n_jobs=2)
        self.model_.fit(self.prepared(X),np.asarray(y)); self.classes_=self.model_.classes_
        return self
