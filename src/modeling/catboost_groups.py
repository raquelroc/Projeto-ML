"""Ablações de grupos sobre entradas determinísticas antes do ajuste por fold."""
from .catboost_model import CatPipeline

FREQUENCY={'qtd_pedidos','qtd_dias_com_pedidos'}
FINANCIAL={'__valor','qtd_pedidos_valor_conhecido','qtd_pedidos_valor_desconhecido','qtd_faixas_valor_distintas','faixa_valor_mais_frequente','faixa_valor_maximo','faixa_valor_minimo','faixa_valor_ultimo_pedido'}
TEMPORAL={'intervalo_maximo_pedidos','intervalo_mediano_pedidos','intervalo_medio_pedidos','intervalo_minimo_pedidos','periodo_historico'}
PAYMENT={'__atraso','faixa_atraso_mais_frequente','faixa_atraso_maximo','faixa_atraso_minimo','faixa_atraso_ultimo_pedido','proporcao_atrasos','proporcao_pagamentos_em_dia','qtd_atrasos_desconhecidos','qtd_faixas_atraso_distintas','qtd_pedidos_atrasados','qtd_pedidos_classificaveis','qtd_pedidos_em_dia','tem_atraso','todos_pedidos_atrasados'}
BEHAVIOR=FREQUENCY|FINANCIAL|TEMPORAL|PAYMENT
CNAE={'cnae_codigo','cnae_divisao','cnae_grupo','cnae_classe','cnae_subclasse'}


def select_inputs(X, group):
    """Não usa frequência, alvo ou qualquer estatística para escolher colunas."""
    groups={'frequencia':FREQUENCY,'valores':FREQUENCY|FINANCIAL,'intervalos':FREQUENCY|TEMPORAL,'pagamentos':FREQUENCY|PAYMENT,'aplicacao':set()}
    if group in groups:
        keep=groups[group]
        return X.drop(columns=[c for c in X if c in BEHAVIOR and c not in keep])
    if group in ('cnae_divisao','cnae_grupo','cnae_classe','cnae_subclasse'):
        return X.drop(columns=[c for c in CNAE if c in X and c!=group])
    raise ValueError(f'Grupo desconhecido: {group}')


class GroupCatPipeline(CatPipeline):
    """Persistência inclui a própria regra de ablação, inclusive em inferência."""
    def input_data(self,X): return select_inputs(X,self.config['input_group'])
    def fit(self,X,y): return super().fit(self.input_data(X),y)
    def predict_proba(self,X): return super().predict_proba(self.input_data(X))
    def prepared(self,X): return super().prepared(self.input_data(X))
