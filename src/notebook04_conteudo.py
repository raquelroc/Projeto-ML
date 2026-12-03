"""Conteúdo do notebook 04, separado do executor para manter sua geração reproduzível."""


def construir(md, code, setup):
    cells = [
        md('''# 04 — Engenharia de atributos e análise das features

Este notebook constrói os datasets da etapa 2 e examina, separadamente, os atributos cadastrais e os derivados dos pedidos. Os gráficos e as relações com o alvo utilizam **somente a partição de treino**, salvo quando a seção informa outro denominador. Execute as células em ordem.

O dataset comportamental é retrospectivo: não há datas de score, janela do alvo ou disponibilidade dos atrasos. Assim, os resultados não comprovam ausência de vazamento nem atividade nos 30 dias anteriores à previsão.'''),
        md('''## 1. Construção e divisão dos dados

O código valida os arquivos brutos, executa as transformações determinísticas e gera os artefatos locais. A separação é feita por cliente em treino, validação e teste; clientes do dataset comportamental herdam a mesma partição do dataset de aplicação. A construção grava novamente os arquivos em `data/processed/`.

Os vocabulários de credores e faixas são obtidos no treino. Em validação cruzada, eles devem ser reaprendidos dentro de cada fold. Os números de atributos incluem o identificador e o alvo, que não entram nos modelos.'''),
        code(setup + '''
import numpy as np
import matplotlib.ticker as mtick
from src.build_datasets import build
from src.model_preparation import make_preprocessor, feature_columns, read_feature_dataset
from src.preprocessing import interval_key
meta = build()
app = read_feature_dataset(PROCESSED / "application_features.csv")
beh = read_feature_dataset(PROCESSED / "behavioral_features_exploratory.csv")
manifest = pd.read_csv(PROCESSED / "split_manifest.csv")
treino = app.merge(manifest, on="id_cliente", validate="one_to_one").query("particao == 'treino'").copy()
bt = beh.merge(manifest, on="id_cliente", validate="one_to_one").query("particao == 'treino'").copy()
print("Dimensões:", meta["dimensoes"])
print("Atributos originais de aplicação:", meta["atributos_originais_aplicacao"])
print("Atributos derivados de aplicação:", meta["atributos_derivados_aplicacao"])
print("Atributos adicionais comportamentais:", meta["atributos_comportamentais_adicionais"])
print("Clientes em treino: aplicação =", len(treino), "| comportamental =", len(bt))'''),
        md('''### 1.1. Como interpretar as partições

A tabela mostra a quantidade de clientes em cada classe por partição. Os percentuais do gráfico são calculados **dentro de cada partição e dataset**; os números à direita são os tamanhos das amostras. Diferenças na população comportamental são esperadas, pois ela inclui somente clientes com pedidos observados. A partição de teste é apresentada para verificação de suporte, não para escolher atributos ou tratamentos.'''),
        code('''for nome, grupos in meta["classes_particao"].items():
    tabela = pd.DataFrame.from_dict(grupos, orient="index").rename(columns={0: "Não inadimplentes", 1: "Inadimplentes", "0": "Não inadimplentes", "1": "Inadimplentes"}).fillna(0)
    tabela["Total"] = tabela.sum(axis=1)
    print("\\n", nome.upper(), "\\n", tabela.to_string())
    proporcoes = tabela[["Não inadimplentes", "Inadimplentes"]].div(tabela["Total"].replace(0, np.nan), axis=0) * 100
    ax = proporcoes.plot.barh(stacked=True, figsize=(9, 3.6), color=["#4c72b0", "#c44e52"])
    for i, total in enumerate(tabela["Total"]): ax.text(101, i, f"n={int(total)}", va="center")
    ax.set_xlim(0, 115); ax.set_xlabel("Percentual de clientes da partição")
    ax.set_ylabel("Partição"); ax.set_title(f"Classes por partição — {nome}")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.55), ncol=2); plt.tight_layout(); plt.show()'''),
        md('''**Leitura e decisão:** compare as barras com os totais, especialmente no conjunto comportamental. Há apenas 18 inadimplentes no teste comportamental nesta extração, o que limita a precisão de métricas. Uma validação cruzada dentro do treino pode apoiar a comparação futura, mantendo o teste final reservado.'''),
        md('''## 2. Funções de visualização

As funções seguintes mantêm a identidade visual e imprimem a tabela usada em cada gráfico. As proporções são calculadas com o denominador indicado em cada seção. Grupos com poucos registros devem ser interpretados com cautela; não há seleção automática de variáveis.'''),
        code('''def grafico_frequencia(serie, titulo, xlabel="Categoria", ordem=None, limite=None):
    valores = serie.astype("string").fillna("[ausente]")
    contagem = valores.value_counts(dropna=False)
    if ordem is not None:
        ordem = [str(x) for x in ordem if str(x) in contagem.index]
        ordem += [x for x in contagem.index if x not in ordem]
        contagem = contagem.reindex(ordem)
    if limite is not None: contagem = contagem.head(limite)
    tabela = pd.DataFrame({"clientes": contagem, "% do conjunto": contagem / len(serie) * 100})
    print(tabela.to_string())
    fig, ax = plt.subplots(figsize=(10, max(3.8, len(tabela) * .42)))
    tabela.iloc[::-1]["clientes"].plot.barh(ax=ax, color="#4c72b0")
    for i, v in enumerate(tabela.iloc[::-1]["clientes"]): ax.text(v, i, f"  {v}", va="center", fontsize=9)
    ax.set_title(titulo); ax.set_xlabel("Número de clientes"); ax.set_ylabel(xlabel); plt.tight_layout(); plt.show()

def taxa_por_grupo(df, coluna, titulo, limite=12):
    validos = df[df.inadimplente.isin([0, 1])].copy()
    validos["grupo"] = validos[coluna].astype("string").fillna("[ausente]")
    resumo = validos.groupby("grupo", dropna=False).inadimplente.agg(clientes="size", inadimplentes="sum", taxa="mean").sort_values("clientes", ascending=False).head(limite)
    resumo["taxa"] *= 100
    print(resumo.to_string())
    graf = resumo.iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, max(3.8, len(graf) * .45)))
    ax.barh(graf.index, graf.taxa, color="#c44e52")
    ax.axvline(validos.inadimplente.mean() * 100, color="#333333", linestyle="--", label="Taxa geral no treino")
    for i, (_, linha) in enumerate(graf.iterrows()): ax.text(linha.taxa + 1, i, f"{linha.taxa:.1f}%  (n={int(linha.clientes)})", va="center", fontsize=9)
    ax.set_xlim(0, max(100, float(graf.taxa.max()) + 30)); ax.set_xlabel("Inadimplentes no grupo (%)"); ax.set_ylabel(coluna); ax.set_title(titulo); ax.legend(); plt.tight_layout(); plt.show()'''),
    ]

    def estudo(titulo, explicacao, codigo, leitura):
        cells.extend([md(f'### {titulo}\n\n{explicacao}'), code(codigo), md(f'**Como interpretar e usar:** {leitura}')])

    cells.append(md('''## 3. Features cadastrais e restrições

Os atributos desta seção são candidatos ao modelo de aplicação, sujeitos à confirmação de que estavam disponíveis no momento da análise inicial de crédito. Valores ausentes nas plataformas foram preenchidos por convenção, após criar indicadores de disponibilidade; isso não comprova que o estabelecimento não tinha cadastro.'''))
    estudo('3.1. Quantidade de credores observados',
           'O gráfico conta clientes de treino por número de segmentos separados pelo parser, inclusive repetições. A documentação descreve até cinco credores, mas há registros com mais de cinco segmentos após a separação por vírgulas; confirme o formato com a fonte. A ausência original é tratada como lista vazia pela convenção da equipe.',
           'grafico_frequencia(treino.qtd_credores_observados, "Clientes por quantidade de credores observados", "Credores observados", ordem=range(6))',
           'A barra zero mistura registros originalmente ausentes e eventuais listas vazias explícitas. Na extração completa, cinco registros resultam em mais de cinco segmentos após o parsing. A divergência pode refletir o formato do texto ou a documentação; confira-a antes de assumir que cada segmento corresponde a um credor. A contagem não representa necessariamente o total real de dívidas.')
    estudo('3.2. Repetições e diversidade de credores',
           'Uma repetição é uma ocorrência de segmento além da primeira. Compare sua distribuição com a quantidade de segmentos distintos, sem eliminar repetições do mesmo segmento.',
           'grafico_frequencia(treino.qtd_credores_repetidos, "Clientes por quantidade de credores repetidos", "Ocorrências repetidas", ordem=range(6))\nprint("Segmentos distintos:\\n", treino.qtd_segmentos_credores.value_counts().sort_index().to_string())',
           'Essas duas medidas distinguem volume observado e diversidade de segmentos. Podem ser redundantes com a quantidade de credores; compare-as em validação sem decidir a partir do gráfico isolado.')
    estudo('3.3. Negativação da empresa e dos sócios',
           'A matriz conta clientes do treino em cada combinação dos indicadores de negativação da empresa e dos sócios. Nulos são mostrados separadamente, caso existam.',
           '''tabela = pd.crosstab(treino.tem_negativacao.astype("string").fillna("[ausente]"), treino.socio_negativado.astype("string").fillna("[ausente]"))
print(tabela.to_string())
ax = tabela.plot.bar(figsize=(9, 4.5), color=["#4c72b0", "#c44e52"])
ax.set_xlabel("Empresa negativada (0 = não; 1 = sim)"); ax.set_ylabel("Clientes de treino"); ax.set_title("Negativação da empresa e dos sócios"); ax.legend(title="Sócio negativado"); plt.xticks(rotation=0); plt.tight_layout(); plt.show()''',
           'A combinação pode capturar uma interação, mas os grupos precisam ter suporte suficiente. `total_restricoes` soma somente as duas contagens exatas de negativações e protestos, não uma medida de gravidade.')
    estudo('3.4. Restrições e inadimplência',
           'A taxa é a proporção de clientes inadimplentes dentro de cada grupo de negativação dos sócios, no treino. O gráfico informa o tamanho de cada grupo e a taxa geral do treino.',
           'taxa_por_grupo(treino, "socio_negativado", "Inadimplência por negativação dos sócios — treino")',
           'A diferença é uma associação exploratória, não causalidade. Confirme o instante em que a informação da Serasa estava disponível para que o atributo não use dados posteriores à previsão.')
    estudo('3.5. Hierarquia de CNAE',
           'A divisão é o primeiro nível hierárquico do código anonimizado. O gráfico mostra as dez divisões mais frequentes no treino; a tabela a seguir informa quantas categorias existem em cada nível.',
           '''for col in ["cnae_divisao", "cnae_grupo", "cnae_classe", "cnae_subclasse"]:
    print(col, "categorias no treino:", treino[col].nunique(dropna=True))
grafico_frequencia(treino.cnae_divisao, "Divisões CNAE mais frequentes — treino", "Divisão anonimizada", limite=10)''',
           'Níveis mais detalhados tendem a gerar mais categorias e possíveis grupos raros. Compare granularidades em validação; os códigos são anonimizados e não devem receber significados da tabela CNAE oficial.')
    estudo('3.6. Disponibilidade de informações digitais',
           'Cada barra representa a porcentagem de clientes de treino que possuía informação registrada antes do preenchimento. Um cliente pode aparecer em várias barras; elas não são partes de um total.',
           '''disponibilidade = treino[["info_ifood_disponivel", "info_google_disponivel", "info_ifood_avaliacoes_disponivel", "info_google_avaliacao_disponivel", "info_google_website_disponivel"]].sum().sort_values()
print(pd.DataFrame({"clientes_com_informação": disponibilidade, "% do treino": disponibilidade / len(treino) * 100}).to_string())
fig, ax = plt.subplots(figsize=(10,4)); (disponibilidade / len(treino) * 100).plot.barh(ax=ax, color="#4c72b0")
ax.set_xlim(0,100); ax.set_xlabel("Clientes de treino com informação (%)"); ax.set_title("Cobertura das informações digitais antes do preenchimento"); plt.tight_layout(); plt.show()''',
           'Cobertura baixa pode tornar estimativas instáveis. Esses indicadores medem informação registrada, não a presença real na plataforma. Compare sua utilidade e possível redundância no treino e na validação.')
    estudo('3.7. Município e concentração da amostra',
           'O gráfico mostra os dez municípios com mais clientes no treino. Percentuais da tabela usam todos os clientes de treino como denominador, mesmo quando apenas os dez maiores são exibidos.',
           'grafico_frequencia(treino.municipio, "Municípios mais frequentes — treino", "Município", limite=10)',
           'O indicador de Fortaleza foi criado pela concentração observada. Municípios pequenos ou desconhecidos podem exigir tratamento de categoria rara, ajustado no treino; não infira risco apenas pela contagem.')

    cells.append(md('''## 4. Features comportamentais

Todas as análises seguintes usam clientes com pedidos registrados **na partição de treino**. As faixas permanecem categorias, e os totais representam somente o histórico fornecido. Um cliente pode ter pedidos indisponíveis na extração; não se estima o restante do histórico.'''))
    estudo('4.1. Quantidade de pedidos por cliente',
           'Cada barra conta clientes de treino por número de pedidos observados. Esse número ajuda a entender o suporte das proporções e dos intervalos calculados para cada cliente.',
           'grafico_frequencia(bt.qtd_pedidos, "Pedidos observados por cliente — treino", "Quantidade de pedidos", ordem=sorted(bt.qtd_pedidos.dropna().unique()))',
           'Uma proporção baseada em poucos pedidos pode variar muito com um novo registro. A concentração em três pedidos também exige investigar se houve limite na extração, sem reconstruir pedidos ausentes.')
    estudo('4.2. Pedidos classificáveis e desconhecidos',
           'A tabela e o gráfico mostram quantos clientes têm cada quantidade de atrasos desconhecidos. Valores desconhecidos não são contados como pagamentos em dia.',
           'grafico_frequencia(bt.qtd_atrasos_desconhecidos, "Atrasos desconhecidos por cliente — treino", "Pedidos com atraso desconhecido", ordem=sorted(bt.qtd_atrasos_desconhecidos.dropna().unique()))\nprint("Pedidos classificáveis por cliente:\\n", bt.qtd_pedidos_classificaveis.value_counts().sort_index().to_string())',
           'O denominador das proporções de atraso é o número de pedidos classificáveis do cliente. Se for zero, a proporção permanece ausente. Pedidos desconhecidos também impedem afirmar que todos atrasaram, salvo quando já existe um pedido em dia que torna essa afirmação falsa.')
    estudo('4.3. Proporção de pedidos atrasados',
           'O histograma conta clientes segundo sua proporção de atrasos entre pedidos classificáveis. Cada cliente tem o mesmo peso; clientes sem pedidos classificáveis ficam fora do gráfico e são contados na saída.',
           '''serie = bt.proporcao_atrasos
print("Clientes com proporção conhecida:", serie.notna().sum(), "| ausente:", serie.isna().sum())
print(serie.describe().to_string())
fig, ax = plt.subplots(figsize=(9,4)); ax.hist(serie.dropna(), bins=np.linspace(0, 1, 11), color="#c44e52", edgecolor="white")
ax.set_xlabel("Proporção de atrasos entre pedidos classificáveis"); ax.set_ylabel("Clientes de treino"); ax.set_title("Distribuição da proporção de pedidos atrasados"); plt.tight_layout(); plt.show()''',
           'Compare concentrações próximas de zero e de um, sempre junto com a quantidade de pedidos classificáveis. A informação de atraso só pode ser preditiva se já fosse conhecida no momento do score, o que ainda não está documentado.')
    estudo('4.4. Proporção de atrasos e inadimplência',
           'O boxplot compara a distribuição da proporção de atrasos por classe do cliente. As quantidades na tabela e no eixo contam clientes com proporção conhecida, não pedidos.',
           '''validos = bt.dropna(subset=["proporcao_atrasos"])
resumo = validos.groupby("inadimplente").proporcao_atrasos.agg(["count", "mean", "median"])
print(resumo.to_string())
grupos = [validos.loc[validos.inadimplente == c, "proporcao_atrasos"] for c in [0,1]]
fig, ax = plt.subplots(figsize=(8,4.5)); ax.boxplot(grupos, tick_labels=[f"Não inadimplente\\n(n={len(grupos[0])})", f"Inadimplente\\n(n={len(grupos[1])})"])
ax.set_ylabel("Proporção de pedidos atrasados"); ax.set_title("Proporção de atrasos por classe — treino"); plt.tight_layout(); plt.show()''',
           'A comparação é descritiva e retrospectiva. Uma diferença não comprova que a variável seria válida antes da definição do alvo, nem que terá desempenho fora da amostra.')
    estudo('4.5. Maior faixa de valor observada',
           'Cada cliente contribui com sua maior faixa de valor entre os pedidos conhecidos. A ordenação usa os limites apenas para identificar a categoria; não há estimativa de valor monetário.',
           '''ordem_valor = sorted(bt.faixa_valor_maximo.dropna().unique(), key=interval_key)
grafico_frequencia(bt.faixa_valor_maximo, "Maior faixa de valor dos pedidos — treino", "Faixa categórica", ordem=ordem_valor)''',
           'A tabela preserva a faixa e inclui a categoria ausente. Compare categorias com suporte suficiente e trate a faixa extrema como intervalo amplo, sem substituir seu valor por ponto médio.')
    estudo('4.6. Maior faixa de atraso observada',
           'Cada cliente contribui com sua maior faixa de atraso conhecida. O gráfico mostra a distribuição dessas categorias em ordem natural, sem estimar dias reais.',
           '''ordem_atraso = sorted(bt.faixa_atraso_maximo.dropna().unique(), key=interval_key)
grafico_frequencia(bt.faixa_atraso_maximo, "Maior faixa de atraso dos pedidos — treino", "Faixa categórica", ordem=ordem_atraso)''',
           'A maior faixa resume apenas os pedidos conhecidos; ela pode ocultar dados desconhecidos. Investigue suporte de cada categoria e disponibilidade temporal antes de usar essa feature.')
    estudo('4.7. Intervalos entre entregas em dias distintos',
           'O histograma descreve o intervalo médio entre datas distintas de entrega de cada cliente. Clientes com menos de duas datas distintas não têm intervalo e ficam fora da distribuição.',
           '''serie = bt.intervalo_medio_pedidos
print("Intervalos conhecidos:", serie.notna().sum(), "| ausentes:", serie.isna().sum())
print(serie.describe().to_string())
fig, ax = plt.subplots(figsize=(9,4)); ax.hist(serie.dropna(), bins=15, color="#4c72b0", edgecolor="white")
ax.set_xlabel("Intervalo médio entre datas de entrega (dias)"); ax.set_ylabel("Clientes de treino"); ax.set_title("Intervalos entre entregas observadas"); plt.tight_layout(); plt.show()''',
           'Esta medida usa datas reais de entrega, não data de compra. A ausência de duas datas não significa frequência zero. O histórico curto e a janela de extração limitam a interpretação.')

    cells.extend([
        md('''## 5. Qualidade, cardinalidade e redundância

O gráfico identifica atributos com ausências no treino; a tabela completa também mostra tipos e cardinalidade. Pares exatamente iguais e atributos constantes são sinais para investigação, não justificam exclusão automática. Os IDs e o alvo aparecem na tabela de auditoria, mas não são entradas preditivas.'''),
        code('''qualidade = pd.DataFrame({"tipo":treino.dtypes.astype(str), "faltantes":treino.isna().sum(), "cardinalidade":treino.nunique(dropna=False)})
print(qualidade.to_string())
constantes = [c for c in treino.columns if treino[c].nunique(dropna=False) <= 1]
pares = [(a,b) for i,a in enumerate(treino.columns) for b in treino.columns[i+1:] if treino[a].equals(treino[b])]
print("Constantes no treino:", constantes)
print("Pares exatamente redundantes no treino:", pares)'''),
        code('''faltantes = treino.isna().sum(); faltantes = faltantes[faltantes > 0].sort_values(ascending=False).head(15)
if faltantes.empty:
    print("Nenhum atributo possui valores ausentes no treino.")
else:
    fig, ax = plt.subplots(figsize=(10, max(3.5, len(faltantes)*.4))); (faltantes.iloc[::-1] / len(treino) * 100).plot.barh(ax=ax, color="#4c72b0")
    ax.set_xlabel("Clientes de treino com valor ausente (%)"); ax.set_title("Até 15 atributos com mais ausências — aplicação"); plt.tight_layout(); plt.show()'''),
        md('''**Implicações para ML:** diferenças entre dados ausentes, zero observado e ausência de histórico devem ser preservadas. Imputação, codificação, escala, agrupamento de categorias raras e seleção devem ser ajustados no treino de cada divisão ou fold. A análise de correlações e redundâncias não substitui validação do modelo.'''),
        md('''## 6. Preparação para modelos futuros

As fábricas abaixo apenas constroem transformadores. Regressão logística utiliza imputação, escala e one-hot; XGBoost utiliza imputação e one-hot; CatBoost preserva categorias textuais. Não há ajuste de estimador, tunagem, reamostragem ou avaliação final. Ao carregar os CSVs, `read_feature_dataset` preserva categorias e códigos CNAE como texto.'''),
        code('''for nome in ["logistica", "catboost", "xgboost"]:
    print(nome, type(make_preprocessor(app, nome)).__name__)
numericas, categoricas = feature_columns(app)
assert not ({"id_cliente", "inadimplente"} & set(numericas + categoricas))
print("Entradas numéricas:", len(numericas), "| categóricas:", len(categoricas))
print("Artefatos disponíveis:", sorted(p.name for p in PROCESSED.iterdir() if p.is_file()))
print("Limitação:", meta["alerta"])'''),
        md('''## 7. Conclusões a registrar

- Atributos com suporte suficiente e possíveis problemas de cobertura: _preencher após análise_.
- Redundâncias e categorias raras a testar em validação: _preencher_.
- Hipóteses comportamentais dependentes de datas e disponibilidade de atraso: _preencher_.
- Tratamentos candidatos para os pipelines de modelagem: _preencher_.

**Limitação central:** as features comportamentais usam o histórico observado integral e não demonstram validade prospectiva. Não utilize resultados do teste para escolher tratamentos ou atributos.''')
    ])
    return cells
