"""Ablações determinísticas de grupos antes de ajustar a floresta por fold."""
from .catboost_groups import select_inputs
from .random_forest_model import ForestPipeline


class GroupForestPipeline(ForestPipeline):
    def fit(self,X,y): return super().fit(select_inputs(X,self.config['input_group']),y)
    def prepared(self,X): return super().prepared(select_inputs(X,self.config['input_group']))
