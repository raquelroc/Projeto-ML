"""Relatório da etapa 2; preserva gráficos e textos salvos nos notebooks."""
import base64
import io
import json
import re
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports' / 'relatorio_preprocessamento_feature_engineering.pdf'
notebooks = {}
for nome in ('03_preprocessing.ipynb', '04_feature_engineering.ipynb'):
    notebooks[nome] = json.loads((ROOT / 'notebooks' / nome).read_text(encoding='utf-8'))
meta = json.loads((ROOT / 'data/processed/preprocessing_metadata.json').read_text(encoding='utf-8'))

plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.parse_math': False})
INK, BLUE, GRAY = '#253746', '#235d85', '#62727c'


def page(title, subtitle=''):
    fig = plt.figure(figsize=(8.27, 11.69), facecolor='white')
    fig.text(.085, .96, 'PRASO  /  CIN0144', fontsize=9, color=BLUE, weight='bold')
    fig.text(.085, .925, title, fontsize=17, color=INK, weight='bold', va='top')
    if subtitle: fig.text(.085, .892, subtitle, fontsize=9, color=GRAY, va='top')
    fig.text(.085, .035, 'Etapa 2 • Pré-processamento e engenharia de atributos • 02/12/2026', fontsize=8, color=GRAY)
    return fig


def paragraph(fig, y, title, content, width=98, size=9.4):
    fig.text(.09, y, title, color=BLUE, fontsize=11, weight='bold', va='top'); y -= .027
    for part in content.split('\n'):
        lines = textwrap.wrap(part, width=width, break_long_words=False, break_on_hyphens=False) or ['']
        fig.text(.09, y, '\n'.join(lines), color=INK, fontsize=size, va='top', linespacing=1.35)
        y -= len(lines) * .0175 + .012
    return y - .008


def output(pdf, fig):
    pdf.savefig(fig); plt.close(fig)


def clean(text):
    return re.sub(r'\s+', ' ', text.replace('**', '').replace('`','').strip())


def celltext(cell):
    return ''.join(cell.get('source', []))


def grafico_dados():
    cells = notebooks['04_feature_engineering.ipynb']['cells']
    resultado = []
    for i, cell in enumerate(cells):
        figures = [out['data']['image/png'] for out in cell.get('outputs', []) if 'image/png' in out.get('data', {})]
        if not figures: continue
        previous = next((celltext(cells[j]) for j in range(i-1, -1, -1) if cells[j]['cell_type'] == 'markdown'), '')
        following = next((celltext(cells[j]) for j in range(i+1, len(cells)) if cells[j]['cell_type'] == 'markdown'), '')
        lines = previous.splitlines()
        title = lines[0].lstrip('# ').strip() if lines else 'Gráfico'
        explanation = clean(' '.join(lines[1:]))
        interpretation = clean(following).removeprefix('Como interpretar e usar:').removeprefix('Leitura e decisão:').strip()
        for j, png in enumerate(figures):
            heading = title
            if len(figures) > 1: heading += ' — ' + (['aplicação', 'comportamental'][j] if j < 2 else str(j+1))
            resultado.append((heading, explanation, interpretation, png))
    return resultado


graficos = grafico_dados()
if not graficos:
    raise RuntimeError('O notebook 04 não contém gráficos salvos; execute-o antes de gerar o relatório.')
OUT.parent.mkdir(parents=True, exist_ok=True)

with PdfPages(OUT, metadata={'Title':'Pré-processamento e feature engineering — Praso', 'Author':'Projeto acadêmico CIN0144'}) as pdf:
    fig=page('Relatório da etapa 2', 'Resultados e orientações para modelagem de aplicação e comportamental')
    y=paragraph(fig,.85,'Objetivo','Consolidar os resultados dos notebooks 03 e 04, registrar as transformações aplicadas e orientar a modelagem, a otimização e a avaliação. O relatório inclui todos os gráficos salvos no notebook 04; o notebook 03 apresenta tabelas de validação, sem gráficos.')
    y=paragraph(fig,y,'Principais resultados','• Os arquivos originais têm 3.000 clientes e 1.977 pedidos. Foram confirmados 664 clientes com pedidos e 2.336 sem pedidos na extração.\n• Os datasets finais têm 3.000 × 71 colunas para aplicação e 664 × 113 para o comportamental retrospectivo; incluem ID e alvo, excluídos das entradas dos modelos.\n• No conjunto comportamental de treino, 445 dos 454 clientes têm três pedidos observados. É preciso investigar a cobertura, sem supor compras adicionais.\n• Os intervalos permanecem categóricos, sem ponto médio; ausências de plataformas foram preenchidas segundo a convenção da equipe, com indicadores anteriores ao preenchimento.')
    y=paragraph(fig,y,'Limitação central','O score, a janela do alvo e a data de disponibilidade do atraso não são conhecidos. O modelo comportamental só pode ser apresentado como retrospectivo e exploratório; não se pode confirmar que os clientes estavam ativos nos 30 dias anteriores ao score ou descartar vazamento temporal.')
    y=paragraph(fig,y,'Leitura dos gráficos',f'As próximas páginas resumem a etapa e reproduzem {len(graficos)} gráficos. Salvo os gráficos das partições, as análises usam apenas o treino. As figuras e as interpretações foram extraídas das saídas e textos salvos no notebook 04; nenhuma métrica de modelo foi criada.')
    output(pdf,fig)

    fig=page('1. Pré-processamento e validação','Resumo das tabelas do notebook 03')
    y=paragraph(fig,.85,'Integridade dos dados','Foram validados esquema, unicidade e ausência de nulos nos IDs, duplicatas, alvo binário, integridade referencial, formatos dos intervalos, indicadores e datas. Na execução salva, não houve duplicatas de IDs ou de linhas, nem pedidos sem cliente correspondente; as datas de entrega foram reconhecidas.')
    y=paragraph(fig,y,'Dimensões e tratamento','Clientes: 3.000 × 19 antes e 3.000 × 30 após a preparação. Pedidos: 1.977 × 5 antes e 1.977 × 6 depois, com pedido_atrasado. Os arquivos brutos são preservados. UF foi removida das features porque era constante; IDs permanecem para junção e rastreabilidade.')
    y=paragraph(fig,y,'Plataformas e credores','Valores faltantes nas cinco colunas de iFood/Google foram substituídos por 0 ou "0", depois da criação dos indicadores de disponibilidade. Isso indica indisponibilidade da informação, não prova ausência de cadastro. Credores ausentes viram lista vazia com indicador da ausência original; repetições são preservadas.')
    y=paragraph(fig,y,'Divergência a investigar','A documentação menciona até cinco credores, mas cinco registros produzem mais de cinco segmentos após a separação por vírgula. Confirme o formato com a fonte antes de tratar cada segmento como um credor. Não se deve extrapolar a contagem observada para o total real de dívidas.')
    y=paragraph(fig,y,'Intervalos e atrasos','Faixas de valor, idade e atraso são preservadas como texto categórico. O intervalo (-100, 0] é pagamento em dia ou antecipado; intervalos estritamente positivos indicam atraso. Há 1.433 pedidos atrasados, 543 em dia ou antecipados e um desconhecido; também há um valor de pedido ausente.')
    output(pdf,fig)

    fig=page('2. Features e partições','Contagens e diagnósticos do notebook 04')
    y=paragraph(fig,.85,'Atributos gerados','O dataset de aplicação contém 17 colunas originais preservadas e 54 derivadas, incluindo indicadores de disponibilidade, restrições, hierarquia CNAE e segmentos de credores. O comportamental acrescenta 42 atributos agregados de pedidos. O dicionário completo está em data/processed/feature_dictionary.csv.')
    y=paragraph(fig,y,'Divisão por cliente','Aplicação: treino 1.442 classe 0 e 658 classe 1; validação e teste, 309 e 141 em cada. Comportamental: treino 359 e 95; validação 86 e 25; teste 81 e 18. Os clientes comuns mantêm a mesma partição. O teste comportamental tem poucos positivos e produzirá estimativas imprecisas; reporte incerteza.')
    y=paragraph(fig,y,'Cobertura e granularidade no treino','Em 2.100 clientes de aplicação no treino, 1.729 têm zero credores observados. CNAE possui 31 divisões, 90 grupos, 93 classes e 129 subclasses. Informações de iFood estão disponíveis para 258 clientes e informações de Google para 143. Cada indicador reflete disponibilidade na base.')
    y=paragraph(fig,y,'Qualidade e redundância','A análise de aplicação no treino não mostrou atributos com valores ausentes após as convenções aplicadas; isso não significa que a informação original estava completa. cnae_codigo e cnae_subclasse são idênticos no treino; alguns indicadores Google e iFood também coincidem. A coluna de categorias de credores desconhecidas é constante no treino por construção, mas pode ser útil fora dele.')
    y=paragraph(fig,y,'Variação comportamental no treino','Entre 454 clientes, 445 têm três pedidos, sete têm dois e dois têm um. Para intervalos médios entre entregas, há 450 clientes com medida e quatro sem; mediana de 21 dias. Isso descreve dias distintos de entrega, não intervalo entre compras necessariamente.')
    output(pdf,fig)

    fig=page('3. Como montar os dois modelos','Plano para a etapa seguinte • nenhuma execução de modelo nesta etapa')
    y=paragraph(fig,.85,'Aplicação: população e atributos','Usar os 3.000 clientes e apenas os atributos que existiam na análise inicial, excluindo ID, alvo e qualquer informação de pedidos. Verificar a data real de obtenção das informações Serasa, plataforma e cadastro. Usar o leitor read_feature_dataset para preservar códigos CNAE e faixas como categorias.')
    y=paragraph(fig,y,'Comportamental: população e atributos','Usar os 664 clientes com pedidos registrados para o estudo retrospectivo. As contagens, proporções, faixas e intervalos temporais descrevem o histórico observado; não são automaticamente válidos no instante do score. Para uso prospectivo, obter data do score, janelas de observação e alvo, eventos e disponibilidade de cada atraso; então reconstruir atributos antes de cada corte.')
    y=paragraph(fig,y,'Preparação por algoritmo','Regressão logística: imputação numérica, escala e one-hot com categorias desconhecidas. CatBoost: categorias textuais, ausências categóricas explícitas e numéricos ausentes preservados conforme suporte do algoritmo. XGBoost: one-hot e imputação numérica, sem escala obrigatória. CatBoost e XGBoost são dependências futuras; os preparadores existentes não treinam estimadores.')
    y=paragraph(fig,y,'Referências para comparação','Começar com um classificador de referência e comparar regressão logística regularizada, CatBoostClassifier e XGBClassifier. Não assumir que maior complexidade melhora ROC-AUC. Para comparar os dois tipos de modelo, avaliar a aplicação também na mesma população de clientes comportamentais, na mesma partição, sem usar atributos de pedidos no modelo de aplicação.')
    y=paragraph(fig,y,'Prevenção de vazamento','Vocabulários de segmentos e faixas foram aprendidos no treino principal. Em validação cruzada devem ser refeitos em cada fold, junto de imputação, one-hot, escala, agrupamento de raras, seleção e reamostragem. O manifesto atual deve ser mantido; não usar o teste para escolher atributos ou tratamentos.')
    output(pdf,fig)

    fig=page('4. Otimização e avaliação','Protocolo proposto para experimentos futuros')
    y=paragraph(fig,.85,'Seleção e otimização','Usar o treino e validação definidos por cliente; realizar busca de hiperparâmetros e validação cruzada apenas no treino, com transformações ajustadas dentro dos folds. Escolher configuração pela ROC-AUC de validação e registrar sementes, parâmetros e versão dos dados. Uma avaliação temporal exige datas confiáveis, ainda indisponíveis.')
    y=paragraph(fig,y,'Desbalanceamento e métricas','Preservar as distribuições originais nesta etapa. Testar modelos sem ponderação e com ponderação; reamostragem, se adotada, somente no treino de cada fold. Além da ROC-AUC principal, avaliar precisão, recall, matriz de confusão em limiares definidos por custo, PR-AUC e calibração de probabilidades. Não escolher limiar com o teste.')
    y=paragraph(fig,y,'Teste final e incerteza','Reservar o teste para a avaliação final da solução escolhida. Reportar tamanho de cada classe, intervalos de confiança quando viáveis e resultados por grupos com suporte adequado. Os 18 positivos no teste comportamental tornam as métricas especialmente instáveis; validação cruzada no treino não substitui a necessidade de uma amostra de teste mais robusta.')
    y=paragraph(fig,y,'Checklist antes da modelagem','1. Confirmar semântica dos credores e cobertura de pedidos.  2. Verificar disponibilidade temporal dos dados.  3. Decidir população elegível e evitar usar históricos posteriores ao score.  4. Garantir reproces­samento dentro dos folds.  5. Comparar modelos na população comum e analisar generalização por período e grupo.')
    y=paragraph(fig,y,'Fontes e rastreabilidade','Este relatório utiliza as saídas salvas dos notebooks 03 e 04 e o manifesto/metadata em data/processed. As análises são descritivas; não houve treino, otimização ou avaliação final de modelos. Testes sintéticos da etapa anterior: seis testes aprovados na última execução registrada.')
    output(pdf,fig)

    for index,(title, explanation, interpretation, png) in enumerate(graficos, start=1):
        fig=page(f'Gráfico {index:02d} de {len(graficos):02d}', title)
        ax=fig.add_axes([.08,.43,.84,.40]); ax.imshow(Image.open(io.BytesIO(base64.b64decode(png)))); ax.axis('off')
        y=paragraph(fig,.395,'O que está sendo apresentado',explanation, width=102, size=9)
        y=paragraph(fig,y,'Interpretação e implicações',interpretation, width=102, size=9)
        output(pdf,fig)

print('PDF criado:', OUT, '| gráficos:', len(graficos))
