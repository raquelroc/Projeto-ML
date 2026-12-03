import hashlib
import re
import unicodedata
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from .preprocessing import interval_key


def make_manifest(clientes):
    train, rest = train_test_split(clientes[['id_cliente','inadimplente']], test_size=.30, stratify=clientes.inadimplente, random_state=42)
    valid, test = train_test_split(rest, test_size=.50, stratify=rest.inadimplente, random_state=42)
    return pd.concat([x.assign(particao=name) for x, name in [(train,'treino'),(valid,'validacao'),(test,'teste')]], ignore_index=True)[['id_cliente','particao']]


def slug(text):
    simplified = unicodedata.normalize('NFKD', str(text)).encode('ascii','ignore').decode().lower()
    simplified = re.sub(r'[^a-z0-9]+', '_', simplified).strip('_')[:35] or 'categoria'
    return simplified + '_' + hashlib.sha1(str(text).encode('utf-8')).hexdigest()[:8]


def client_features(c):
    x = c.copy()
    x['municipio_fortaleza'] = x.municipio.astype('string').str.upper().eq('FORTALEZA').astype('Int64')
    for col, new in [('serasa_contagem_negativacoes','tem_negativacao'),('serasa_contagem_protestos','tem_protesto')]:
        x[new] = pd.to_numeric(x[col], errors='coerce').gt(0).where(x[col].notna(), pd.NA).astype('Int64')
    x['socio_negativado'] = x.serasa_socio_tem_negativacao.astype('Int64')
    a, b = x.tem_negativacao.astype('boolean'), x.socio_negativado.astype('boolean')
    x['empresa_e_socio_negativados'] = (a & b).astype('Int64')
    x['total_restricoes'] = x.serasa_contagem_negativacoes + x.serasa_contagem_protestos
    x['qtd_credores_observados'] = x.serasa_credores.map(len)
    x['qtd_segmentos_credores'] = x.serasa_credores.map(lambda v: len(set(v)))
    x['qtd_credores_repetidos'] = x.qtd_credores_observados - x.qtd_segmentos_credores
    x['tem_credores'] = x.qtd_credores_observados.gt(0).astype(int)
    parts = x.cnae_codigo.astype('string').str.extract(r'^(\d{2})\.(\d{2})-(\d)-(\d{2})$')
    x['cnae_divisao'] = parts[0]
    x['cnae_grupo'] = parts[0] + '.' + parts[1]
    x['cnae_classe'] = x.cnae_grupo + '-' + parts[2]
    x['cnae_subclasse'] = x.cnae_classe + '-' + parts[3]
    x = x.drop(columns=['serasa_credores'])
    if x.uf.nunique(dropna=False) == 1: x = x.drop(columns='uf')
    return x


def fit_vocab(clientes, pedidos, train_ids):
    c = clientes[clientes.id_cliente.isin(train_ids)]
    p = pedidos[pedidos.id_cliente.isin(train_ids)]
    return {'credores': sorted({s for lst in c.serasa_credores for s in lst}),
            'valor': sorted(p.valor.dropna().unique().tolist(), key=interval_key),
            'atraso': sorted(p.atraso.dropna().unique().tolist(), key=interval_key)}


def add_creditor_segments(features, clientes, vocab):
    result = features.copy()
    for segment in vocab:
        result['credores_qtd_' + slug(segment)] = clientes.serasa_credores.map(lambda lst: lst.count(segment)).to_numpy()
    known = set(vocab)
    result['credores_qtd_segmentos_desconhecidos'] = clientes.serasa_credores.map(lambda lst: sum(v not in known for v in lst)).to_numpy()
    return result


def extrema(s, highest=False):
    values = s.dropna().tolist()
    return (max if highest else min)(values, key=interval_key) if values else pd.NA


def moda(s):
    count = s.dropna().value_counts()
    if count.empty: return pd.NA
    # Empates: menor faixa na ordem natural.
    return min(count[count == count.max()].index, key=interval_key)


def aggregate_orders(pedidos, vocab):
    rows = []
    for cliente, g in pedidos.groupby('id_cliente', sort=True):
        g = g.sort_values(['data_entrega','id_pedido'], kind='stable')
        d = g.pedido_atrasado
        true, false, unknown = int((d == 1).sum()), int((d == 0).sum()), int(d.isna().sum())
        known = true + false
        datas = pd.Series(g.data_entrega.dropna().unique()).sort_values()
        diffs = datas.diff().dropna().dt.total_seconds() / 86400
        row = {'id_cliente':cliente, 'qtd_pedidos':len(g), 'qtd_dias_com_pedidos':len(datas),
               'qtd_pedidos_valor_conhecido':int(g.valor.notna().sum()), 'qtd_pedidos_valor_desconhecido':int(g.valor.isna().sum()),
               'qtd_pedidos_atrasados':true, 'qtd_pedidos_em_dia':false, 'qtd_atrasos_desconhecidos':unknown,
               'qtd_pedidos_classificaveis':known, 'proporcao_atrasos':true/known if known else np.nan,
               'proporcao_pagamentos_em_dia':false/known if known else np.nan,
               'tem_atraso':1 if true else (pd.NA if unknown else 0),
               'todos_pedidos_atrasados':0 if false else (pd.NA if unknown else 1),
               'intervalo_medio_pedidos':diffs.mean() if len(diffs) else np.nan,
               'intervalo_mediano_pedidos':diffs.median() if len(diffs) else np.nan,
               'intervalo_maximo_pedidos':diffs.max() if len(diffs) else np.nan,
               'intervalo_minimo_pedidos':diffs.min() if len(diffs) else np.nan,
               'periodo_historico':(datas.iloc[-1]-datas.iloc[0]).days if len(datas) else np.nan}
        for col in ['atraso','valor']:
            s = g[col]; denom = s.notna().sum()
            row[f'faixa_{col}_maximo'] = extrema(s, True)
            row[f'faixa_{col}_minimo'] = extrema(s)
            row[f'faixa_{col}_mais_frequente'] = moda(s)
            row[f'faixa_{col}_ultimo_pedido'] = s.iloc[-1]
            row[f'qtd_faixas_{col}_distintas'] = s.nunique()
            for categoria in vocab[col]: row[f'proporcao_faixa_{col}_{slug(categoria)}'] = (s == categoria).sum() / denom if denom else np.nan
            row[f'proporcao_faixa_{col}_desconhecida_treino'] = (s.notna() & ~s.isin(vocab[col])).sum() / denom if denom else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def integrate(application, aggregate):
    if application.id_cliente.isna().any() or application.id_cliente.duplicated().any() or aggregate.id_cliente.isna().any() or aggregate.id_cliente.duplicated().any(): raise ValueError('IDs inválidos para junção 1:1')
    result = application.merge(aggregate, on='id_cliente', how='inner', validate='one_to_one')
    if len(result) != len(aggregate): raise ValueError('Há pedidos agregados sem cliente')
    return result
