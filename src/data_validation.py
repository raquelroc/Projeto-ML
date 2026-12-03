import pandas as pd
from .preprocessing import parse_interval

CLIENT_COLUMNS = ['id_cliente','uf','municipio','segmento_cliente','natureza_juridica','fonte_cliente','cnae_codigo','capital_social','idade_cnpj','serasa_contagem_negativacoes','serasa_contagem_protestos','serasa_credores','serasa_socio_tem_negativacao','ifood_contagem_avaliacoes','ifood_faixa_preco','google_maps_avaliacao','google_maps_contagem_avaliacoes','google_maps_tem_website','inadimplente']
ORDER_COLUMNS = ['id_pedido','id_cliente','valor','atraso','data_entrega']
CLIENT_INTERVALS = ['capital_social','idade_cnpj','ifood_contagem_avaliacoes','google_maps_avaliacao','google_maps_contagem_avaliacoes']


def validate_raw(clientes, pedidos):
    problemas = []
    for name, df, cols, key in [('clientes', clientes, CLIENT_COLUMNS, 'id_cliente'), ('pedidos', pedidos, ORDER_COLUMNS, 'id_pedido')]:
        missing = set(cols) - set(df.columns)
        if missing:
            raise ValueError(f'{name}: colunas ausentes: {sorted(missing)}')
        if df[key].isna().any() or df[key].duplicated().any():
            problemas.append(f'{name}: identificador nulo ou duplicado')
        if df.duplicated().any():
            problemas.append(f'{name}: linhas duplicadas')
    if pedidos.id_cliente.isna().any() or (~pedidos.id_cliente.isin(clientes.id_cliente)).any():
        problemas.append('pedidos: cliente nulo ou sem cadastro')
    if clientes.inadimplente.isna().any() or not clientes.inadimplente.isin([0,1]).all():
        problemas.append('alvo ausente ou fora de 0/1')
    for col in ['serasa_socio_tem_negativacao','google_maps_tem_website']:
        if not clientes[col].dropna().isin([0,1]).all():
            problemas.append(f'{col}: indicador inválido')
    for col in ['serasa_contagem_negativacoes','serasa_contagem_protestos']:
        s = pd.to_numeric(clientes[col], errors='coerce')
        if (clientes[col].notna() & s.isna()).any() or (s.dropna() < 0).any() or ((s.dropna() % 1) != 0).any():
            problemas.append(f'{col}: contagem inválida')
    for df, cols in [(clientes, CLIENT_INTERVALS), (pedidos, ['valor','atraso'])]:
        for col in cols:
            invalidos = df[col].dropna().map(lambda x: parse_interval(x) is None)
            if invalidos.any(): problemas.append(f'{col}: {invalidos.sum()} intervalos inválidos')
    if pedidos.valor.dropna().map(lambda x: parse_interval(x) is not None and float(parse_interval(x)[1]) < 0).any():
        problemas.append('valor: faixa com limite inferior negativo')
    datas = pd.to_datetime(pedidos.data_entrega, errors='coerce')
    if datas.isna().any(): problemas.append(f'data_entrega: {datas.isna().sum()} datas ausentes ou inválidas')
    if problemas:
        raise ValueError('Validação dos dados falhou: ' + '; '.join(problemas))
    return {'clientes': len(clientes), 'pedidos': len(pedidos), 'clientes_com_pedidos': int(pedidos.id_cliente.nunique()), 'classes': clientes.inadimplente.value_counts().sort_index().to_dict(), 'pedidos_por_cliente': pedidos.groupby('id_cliente').size().value_counts().sort_index().to_dict()}
