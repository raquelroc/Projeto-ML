"""Executa as transformações determinísticas e salva os artefatos locais."""
import json
import pandas as pd
from .data_loader import PROCESSED, load_raw
from .data_validation import validate_raw, CLIENT_COLUMNS
from .preprocessing import preprocess
from .feature_engineering import make_manifest, client_features, fit_vocab, add_creditor_segments, aggregate_orders, integrate, slug


def build():
    clientes, pedidos = load_raw()
    validacao = validate_raw(clientes, pedidos)
    c, p = preprocess(clientes, pedidos)
    manifest = make_manifest(c)
    train_ids = set(manifest.loc[manifest.particao == 'treino','id_cliente'])
    vocab = fit_vocab(c, p, train_ids)
    application = add_creditor_segments(client_features(c), c, vocab['credores'])
    aggs = aggregate_orders(p, vocab)
    behavioral = integrate(application, aggs)
    assert application.id_cliente.is_unique and behavioral.id_cliente.is_unique
    assert set(behavioral.id_cliente).issubset(set(application.id_cliente))
    assert not (set(aggs.columns) - {'id_cliente'}) & set(application.columns)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    serial = c.copy(); serial['serasa_credores'] = serial.serasa_credores.map(lambda x: json.dumps(x, ensure_ascii=False))
    for df, filename in [(serial,'clientes_preprocessed.csv'),(p,'pedidos_preprocessed.csv'),(application,'application_features.csv'),(behavioral,'behavioral_features_exploratory.csv'),(manifest,'split_manifest.csv')]:
        df.to_csv(PROCESSED / filename, index=False, encoding='utf-8')
    train_behavior = behavioral.merge(manifest, on='id_cliente', validate='one_to_one')
    app_split = application.merge(manifest, on='id_cliente', validate='one_to_one')
    dist = {name: pd.crosstab(df.particao, df.inadimplente).reindex(index=['treino','validacao','teste'], columns=[0,1], fill_value=0).to_dict(orient='index') for name,df in [('aplicacao',app_split),('comportamental',train_behavior)]}
    for campo in ('atraso', 'valor'):
        vocab[campo] = [{'valor': x, 'coluna': f'proporcao_faixa_{campo}_{slug(x)}'} for x in vocab[campo]]
    vocab['credores'] = [{'valor':x,'coluna':'credores_qtd_'+slug(x)} for x in vocab['credores']]
    mapeamento_vocab = {item['coluna']: (grupo, item['valor']) for grupo, items in vocab.items() for item in items}
    originais = set(CLIENT_COLUMNS) - ({'uf'} if 'uf' not in application else set()) - {'serasa_credores'}
    rows=[]
    for col in behavioral.columns:
        base = col in application.columns
        origem = 'clientes' if base else 'pedidos agregados'
        tipo = str(behavioral[col].dtype)
        if col in originais: trans = 'Original; padronização textual ou convenção de plataforma quando aplicável.'
        elif col.startswith('proporcao_faixa_'): trans = 'Proporção entre valores conhecidos; vocabulário ajustado no treino; desconhecidos em coluna própria.'
        elif col.startswith('credores_qtd_'): trans = 'Contagem de ocorrências por segmento; vocabulário ajustado no treino.'
        elif col.startswith('faixa_'): trans = 'Categoria original; ordem de intervalos apenas para extremos ou desempate da moda.'
        elif not base: trans = 'Agregação determinística do histórico observado, sem ponto médio.'
        else: trans = 'Derivação determinística de atributos cadastrais.'
        descricao = col.replace('_',' ')
        if col in mapeamento_vocab:
            grupo, categoria = mapeamento_vocab[col]
            descricao = f'Ocorrências do segmento {categoria}' if grupo == 'credores' else f'Proporção de pedidos na faixa de {grupo} {categoria}'
        limit = ('Retrospectivo; disponibilidade antes do score e cobertura não comprovadas.' if not base else 'Disponibilidade na análise inicial deve ser confirmada.')
        if col.startswith('cnae_'): limit = 'CNAE anonimizado; não associar à classificação econômica oficial.'
        if 'credor' in col: limit = 'Documentação informa até cinco; alguns registros têm mais de cinco segmentos após parsing. Ausência não comprova inexistência de dívidas.'
        rows.append({'nome_atributo':col,'dataset_origem':origem,'tipo':tipo,'descricao':descricao,'transformacao':trans,'justificativa':'Descrição cadastral ou comportamento observado para hipótese preditiva; não implica seleção.','modelo':'aplicação e comportamental' if base else 'comportamental exploratório','limitacoes':limit})
    pd.DataFrame(rows).to_csv(PROCESSED/'feature_dictionary.csv', index=False, encoding='utf-8')
    metadata = {'validacao': validacao, 'dimensoes': {'clientes_preprocessed':list(c.shape),'pedidos_preprocessed':list(p.shape),'aplicacao':list(application.shape),'comportamental':list(behavioral.shape)}, 'classes_particao':dist, 'atributos_originais_aplicacao':len(originais), 'atributos_derivados_aplicacao':len(application.columns)-len(originais), 'atributos_comportamentais_adicionais':len(behavioral.columns)-len(application.columns), 'vocabularios_ajustados_no_treino':vocab, 'alerta':'Modelo comportamental retrospectivo; datas do score, alvo e disponibilidade do atraso ausentes. Não comprova atividade ou ausência de vazamento.', 'divisao':'estratificada por cliente 70/15/15, random_state=42; comportamental herda partições', 'desempates':'moda: menor faixa; último pedido: data de entrega e id_pedido crescentes', 'proporcoes_faixas':'denominador: pedidos com faixa conhecida, inclusive categorias não vistas no treino'}
    (PROCESSED/'preprocessing_metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=lambda x: int(x)), encoding='utf-8')
    return metadata


if __name__ == '__main__':
    print(json.dumps(build(), ensure_ascii=False, indent=2, default=str))
