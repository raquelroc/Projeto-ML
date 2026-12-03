"""Carrega apenas treino/validação e reconstrói dados anteriores aos vocabulários."""
import hashlib
import json
import pandas as pd
from src.data_loader import PROCESSED, RAW, ROOT, load_raw
from src.data_validation import validate_raw
from src.preprocessing import preprocess
from src.feature_engineering import client_features, aggregate_orders


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_scenarios():
    raw_c, raw_p = load_raw()
    validate_raw(raw_c, raw_p)
    c,p = preprocess(raw_c, raw_p)
    manifest = pd.read_csv(PROCESSED/'split_manifest.csv')
    if manifest.id_cliente.duplicated().any() or manifest.id_cliente.isna().any() or set(manifest.id_cliente) != set(c.id_cliente) or set(manifest.particao) != {'treino','validacao','teste'}:
        raise ValueError('Manifesto inválido ou incompatível com os clientes')
    static = client_features(c)
    static['__credores'] = c.serasa_credores.map(lambda x: json.dumps(x, ensure_ascii=False))
    # A lista é preservada sem aprender vocabulário; ausências não entram no denominador.
    raw_lists = p.groupby('id_cliente').agg(__valor=('valor',lambda s: json.dumps(s.dropna().tolist(),ensure_ascii=False)), __atraso=('atraso',lambda s: json.dumps(s.dropna().tolist(),ensure_ascii=False))).reset_index()
    aggs = aggregate_orders(p, {'valor':[], 'atraso':[]})
    aggs = aggs.drop(columns=['proporcao_faixa_valor_desconhecida_treino','proporcao_faixa_atraso_desconhecida_treino'])
    base = static.merge(manifest, on='id_cliente', validate='one_to_one')
    # O teste é removido antes dos experimentos; nunca calcular previsões nele.
    base = base[base.particao.isin(['treino','validacao'])].copy()
    matched = base[base.id_cliente.isin(raw_lists.id_cliente)].copy()
    behavioral = matched.merge(aggs, on='id_cliente', validate='one_to_one').merge(raw_lists, on='id_cliente', validate='one_to_one')
    scenarios = {}
    for name,df in [('A',base),('B',matched),('C',behavioral)]:
        parts={}
        for part in ('treino','validacao'):
            subset=df[df.particao==part].copy().reset_index(drop=True)
            parts[part]={'ids':subset.id_cliente.copy(),'y':subset.inadimplente.astype(int).copy(), 'X':subset.drop(columns=['id_cliente','inadimplente','particao'])}
        scenarios[name]=parts
    if list(scenarios['B']['validacao']['ids']) != list(scenarios['C']['validacao']['ids']): raise ValueError('Populações B e C não alinhadas')
    return scenarios, {'manifest_sha256':digest(PROCESSED/'split_manifest.csv'), 'clientes_sha256':digest(RAW/'credito_aplicacao_clientes_final.csv'), 'pedidos_sha256':digest(RAW/'credito_comportamental_pedidos_final.csv'), 'pipeline_sha256':digest(ROOT/'src/modeling/pipelines.py')}
