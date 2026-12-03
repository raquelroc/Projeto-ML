"""Gera um relatório agregado em PDF a partir dos CSVs locais, sem salvar dados individuais."""
from pathlib import Path
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parents[1]
clientes = pd.read_csv(ROOT / 'data/raw/credito_aplicacao_clientes_final.csv')
pedidos = pd.read_csv(ROOT / 'data/raw/credito_comportamental_pedidos_final.csv')
saida = ROOT / 'reports/relatorio_eda_praso.pdf'
saida.parent.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.parse_math': False, 'font.size': 10})
AZUL, VERMELHO, CINZA = '#25618a', '#c05a57', '#546574'


def pagina(titulo, subtitulo=''):
    fig = plt.figure(figsize=(8.27, 11.69), facecolor='white')
    fig.text(.085, .95, 'PRASO  /  CIÊNCIA DE DADOS', color=AZUL, weight='bold', fontsize=9)
    fig.text(.085, .91, titulo, fontsize=19, weight='bold', color='#172b3a')
    if subtitulo:
        fig.text(.085, .882, subtitulo, fontsize=9, color=CINZA)
    fig.text(.085, .035, 'CIN0144 • EDA exploratória • 01/12/2026', fontsize=8, color=CINZA)
    return fig


def bloco(fig, y, titulo, texto, largura=96):
    fig.text(.09, y, titulo, fontsize=11.3, weight='bold', color=AZUL, va='top')
    y -= .025
    for paragrafo in texto.split('\n'):
        linhas = textwrap.wrap(paragrafo, width=largura, break_long_words=False, break_on_hyphens=False) or ['']
        fig.text(.09, y, '\n'.join(linhas), fontsize=9.5, color='#263640', va='top', linespacing=1.35)
        y -= len(linhas) * .0175 + .012
    return y - .008


def salvar(pdf, fig):
    pdf.savefig(fig, bbox_inches=None)
    plt.close(fig)


with PdfPages(saida, metadata={'Title': 'Relatório de EDA — Praso', 'Author': 'Projeto acadêmico CIN0144'}) as pdf:
    fig = pagina('Relatório de análise exploratória', 'Clientes e pedidos • achados, limitações e próximos passos')
    y = bloco(fig, .84, 'Objetivo', 'Consolidar os resultados dos notebooks 01 e 02 e orientar o pré-processamento, a engenharia de atributos e a comparação futura de modelos para previsão de inadimplência.')
    y = bloco(fig, y, 'Bases analisadas', '3.000 clientes, 19 atributos e 1.977 pedidos, com cinco atributos. Há pedidos para 664 clientes; os demais 2.336 não têm pedidos no arquivo. As conclusões descrevem esta extração, não necessariamente toda a operação.')
    y = bloco(fig, y, 'Leituras principais', '• A inadimplência é 31,33% dos clientes. Informações de plataformas e credores apresentam muitos valores ausentes.\n• Os atributos financeiros e de atraso são faixas anonimizadas; limites muito amplos tornam seus pontos médios e médias pouco confiáveis.\n• O histórico observado é curto: 651 dos 664 clientes com pedidos têm exatamente três registros. Investigar se há limite de extração.\n• Não há instante de score, janela do alvo ou data de disponibilidade do atraso. O histórico completo pode conter vazamento e não está pronto para modelagem comportamental.')
    y = bloco(fig, y, 'Escopo e método', 'Os gráficos seguintes reproduzem ou resumem as análises dos notebooks a partir dos CSVs. Taxas são descritivas, não causais; nenhuma métrica de desempenho de modelo foi calculada. Não foram usados nomes ou registros individuais no relatório.')
    salvar(pdf, fig)

    fig = pagina('1. Clientes e qualidade dos dados', 'EDA 01 • distribuição do alvo e informações ausentes')
    ax = fig.add_axes([.09, .65, .27, .18])
    classes = clientes.inadimplente.value_counts().reindex([0, 1]); ax.bar(['Não inadimplente', 'Inadimplente'], classes, color=[AZUL, VERMELHO]); ax.set_title('Clientes por classe', fontsize=10); ax.set_ylabel('Clientes');
    for i, v in enumerate(classes): ax.text(i, v+35, f'{v:,}\n({v/len(clientes):.2%})', ha='center', fontsize=9)
    ax.set_ylim(0, 2600); ax.spines[['top','right']].set_visible(False)
    ax = fig.add_axes([.67, .65, .24, .18])
    cols = ['google_maps_avaliacao','ifood_contagem_avaliacoes','google_maps_tem_website','ifood_faixa_preco','serasa_credores']
    rotulos = ['Nota Google Maps','Avaliações iFood','Website Google','Faixa preço iFood','Credores Serasa']
    faltas = clientes[cols].isna().mean()*100
    ax.barh(rotulos[::-1], faltas.to_numpy()[::-1], color=AZUL); ax.set_xlim(0, 110); ax.set_xlabel('% de clientes'); ax.set_title('Valores ausentes', fontsize=10); ax.spines[['top','right']].set_visible(False)
    for i, v in enumerate(faltas.to_numpy()[::-1]): ax.text(v+1, i, f'{v:.1f}%', va='center', fontsize=8)
    y = bloco(fig, .60, 'Resultados e interpretação', 'O alvo tem 2.060 clientes na classe 0 e 940 na classe 1, sem valores ausentes. Um classificador que sempre previsse classe 0 acertaria 68,67%, mas não identificaria inadimplentes. A ROC-AUC avalia ordenação; avalie também calibração e métricas por limiar.')
    y = bloco(fig, y, 'Cobertura e representatividade', 'Os valores ausentes podem indicar ausência de cadastro, falta de cobertura ou outro processo de coleta: confirme com a fonte. Apenas CE aparece em UF; Fortaleza concentra 1.934 clientes (64,47%). Não se pode presumir que o desempenho se generalize a outras regiões.')
    y = bloco(fig, y, 'Qualidade', 'Não foram encontrados IDs de cliente duplicados ou nulos, nem linhas duplicadas. CNAE tem 153 códigos, muitos raros. Em website Google, existem 208 valores 1 e 2.792 ausentes; o nulo não deve ser convertido automaticamente em 0.')
    salvar(pdf, fig)

    fig = pagina('2. Relações com inadimplência', 'EDA 01 • taxas por grupo e correlações')
    grupos = clientes.groupby('serasa_socio_tem_negativacao').inadimplente.agg(['size','mean']).reindex([0,1])
    ax = fig.add_axes([.10,.65,.27,.18]); ax.bar(['Indicador 0','Indicador 1'], grupos['mean']*100, color=[AZUL,VERMELHO]); ax.axhline(clientes.inadimplente.mean()*100, color='#444', ls='--', lw=1); ax.set_ylim(0,55); ax.set_ylabel('Inadimplentes (%)'); ax.set_title('Negativação de sócios', fontsize=10)
    for i, (_, r) in enumerate(grupos.iterrows()): ax.text(i,r['mean']*100+1.2,f"{r['mean']*100:.1f}%\nn={int(r['size'])}",ha='center',fontsize=9)
    ax.spines[['top','right']].set_visible(False)
    municipio=clientes.groupby('municipio').inadimplente.agg(['size','mean']).sort_values('size',ascending=False).head(6).iloc[::-1]
    ax=fig.add_axes([.66,.65,.25,.18]); ax.barh(municipio.index,municipio['mean']*100,color=AZUL); ax.axvline(clientes.inadimplente.mean()*100,color='#444',ls='--',lw=1); ax.set_xlim(0,50); ax.set_xlabel('Inadimplentes no município (%)'); ax.set_title('Municípios com mais clientes',fontsize=10); ax.spines[['top','right']].set_visible(False)
    for i,(_,r) in enumerate(municipio.iterrows()): ax.text(r['mean']*100+.6,i,f"n={int(r['size'])}",va='center',fontsize=7.5)
    y=bloco(fig,.60,'O que os gráficos mostram','A linha tracejada é a taxa geral de 31,33%. Para negativação dos sócios, os grupos 0 e 1 têm taxas de 22,12% (n=1.573) e 41,49% (n=1.427). Nos municípios, cada taxa usa como denominador os clientes daquele município; a quantidade de registros dá contexto à estabilidade da estimativa.')
    y=bloco(fig,y,'Outros padrões da EDA','No Segmento 16, a taxa é 23,98% (613 clientes), e no Segmento 20 é 35,30% (609). A correlação de Spearman da idade aproximada do CNPJ com o alvo é -0,230; a de contagem de negativações é 0,149. São relações marginais, não desempenho de modelo ou efeito causal.')
    y=bloco(fig,y,'Cuidados','Categorias pequenas podem apresentar taxas extremas por acaso. Comparações usam a base completa e devem gerar hipóteses, não seleção definitiva de atributos. Confirme se informações Serasa e de plataformas estavam disponíveis na data da análise inicial.')
    salvar(pdf, fig)

    fig = pagina('3. Pedidos, valores e atrasos', 'EDA 02 • distribuições e composição da amostra')
    ax=fig.add_axes([.23,.65,.25,.18]); vals=pedidos.valor.value_counts().reindex(['(0, 500]','(500, 1000]','(1000, 2000]','(2000, 10000000]']); ax.barh(['até 500','500–1.000','1.000–2.000','2.000–10 milhões'][::-1],vals.to_numpy()[::-1],color=AZUL); ax.set_xlabel('Pedidos'); ax.set_title('Faixas de valor',fontsize=10); ax.spines[['top','right']].set_visible(False)
    for i,v in enumerate(vals.to_numpy()[::-1]): ax.text(v+15,i,str(v),va='center',fontsize=8)
    ax.set_xlim(0,1900)
    ax=fig.add_axes([.65,.65,.26,.18]); atrasos=np.array([1433,543]); ax.bar(['Atrasados','Não atrasados'],atrasos,color=[VERMELHO,AZUL]); ax.set_ylim(0,1800); ax.set_title('Pedidos classificáveis',fontsize=10); ax.set_ylabel('Pedidos'); ax.spines[['top','right']].set_visible(False)
    for i,v in enumerate(atrasos): ax.text(i,v+35,f'{v}\n({v/1976:.1%})',ha='center',fontsize=9)
    y=bloco(fig,.60,'Cobertura temporal e integridade','Entregas entre 25/04/2022 e 01/04/2026. Há 899 dias, 52 semanas e dois meses sem pedidos entre os extremos, sem evidência de sua causa. Não há pedidos sem cliente correspondente nem IDs de pedido duplicados. Há um valor e um atraso ausentes.')
    y=bloco(fig,y,'Os gráficos e seus denominadores','A faixa de menor valor contém 1.577 pedidos; a faixa de 2.000 a 10 milhões contém 24. Entre 1.976 pedidos com atraso classificável, 1.433 (72,52%) estão atrasados e 543 (27,48%) não atrasados; um é indeterminado. Isso é uma taxa por pedido, não por cliente.')
    y=bloco(fig,y,'Pontos médios não recuperam o valor real','A faixa (2.000, 10.000.000] recebe ponto médio 5.001.000; a mediana aproximada por pedido é 250 e a média, cerca de 61.120. Para atraso, a faixa (60, 10.000.000] recebe 5.000.030 dias. Essas médias ficam distorcidas e não devem orientar decisões isoladamente.')
    salvar(pdf,fig)

    fig=pagina('4. Integração e risco temporal','EDA 02 • comportamento por cliente e alvo')
    ax=fig.add_axes([.11,.67,.35,.16]); ax.bar(['Com histórico','Sem histórico'],[664,2336],color=[AZUL,'#9eabb4']); ax.set_title('Clientes por histórico observado',fontsize=10); ax.set_ylabel('Clientes'); ax.set_ylim(0,2800); ax.spines[['top','right']].set_visible(False)
    for i,v in enumerate([664,2336]): ax.text(i,v+35,str(v),ha='center',fontsize=9)
    ax=fig.add_axes([.59,.67,.29,.16]); ax.bar(['Classe 0','Classe 1'],[69.1381,85.628],color=[AZUL,VERMELHO]); ax.set_ylim(0,105); ax.set_ylabel('Média por cliente (%)'); ax.set_title('Proporção de pedidos atrasados',fontsize=10); ax.spines[['top','right']].set_visible(False)
    for i,(v,n) in enumerate([(69.1381,526),(85.628,138)]): ax.text(i,v+2,f'{v:.1f}%\nn={n}',ha='center',fontsize=9)
    y=bloco(fig,.62,'Interpretação da integração','A junção é um para um após agregar pedidos por cliente. Não ter histórico no arquivo não significa nunca ter comprado. Entre os clientes com histórico, a média das proporções individuais de pedidos atrasados é 69,14% na classe 0 e 85,63% na classe 1. Cada cliente pesa igualmente; essa não é a proporção de todos os pedidos agrupados.')
    y=bloco(fig,y,'Limitação crítica para score comportamental','As agregações usam todo o histórico disponível. A data do score, a janela de observação, a janela de inadimplência e o instante em que cada atraso ficou conhecido não estão nos arquivos. Portanto, não é possível comprovar que os atributos antecedem o alvo ou determinar quem estava ativo nos 30 dias anteriores ao score.')
    y=bloco(fig,y,'Próxima ação necessária','Obter um calendário de eventos e a definição operacional do alvo. Construir exemplos por cliente e data de score usando somente eventos disponíveis até o corte, com a janela de desfecho posterior e os clientes ativos segundo a regra confirmada. Se os dados não forem obtidos, apresentar o modelo comportamental apenas como estudo exploratório, sem alegar validade prospectiva.')
    salvar(pdf,fig)

    fig=pagina('5. Recomendações de pré-processamento','Ordem de execução proposta para as próximas etapas')
    y=bloco(fig,.84,'1. Definir população e divisão','Aplicação: apenas atributos disponíveis na análise inicial, sem pedidos. Comportamental: clientes elegíveis e ativos na data do score, após definir cortes e janelas. Reservar teste final; quando a cronologia existir, priorizar divisão temporal e evitar o mesmo cliente atravessando conjuntos quando isso não refletir o cenário operacional.')
    y=bloco(fig,y,'2. Validar e preservar','Checar esquema, IDs, faixas, datas, regras de domínio, integridade referencial e cobertura. Preservar dados originais e registrar motivo de ausência; não assumir que nulo em credor, plataforma ou histórico significa zero. A semântica de atrasos negativos precisa de confirmação.')
    y=bloco(fig,y,'3. Transformar por tipo','Para intervalos, testar a categoria original ordenada ou limites e sinalizar faixas extremas; pontos médios são apenas aproximações e devem ser comparados em validação. Para numéricas, testar imputação e escalonamento quando necessários. Para categorias, considerar one-hot, tratamento de raras e desconhecidas. Manter identificadores fora das entradas.')
    y=bloco(fig,y,'4. Evitar vazamento estatístico','Ajustar imputadores, escaladores, agrupamento de raras, seleção de atributos e eventuais pesos ou reamostragem somente no treino de cada partição. Usar pipeline por tipo de coluna e validação; não ajustar parâmetros com validação ou teste. Manter resultados e sementes reproduzíveis.')
    y=bloco(fig,y,'5. Verificar representatividade','Amostra concentrada no Ceará, muitas categorias raras e 664 clientes com pedidos limitam a generalização. Confirmar se há um teto de três pedidos por cliente, a origem da amostra e a estabilidade dos dados ao longo do tempo. Não tratar lacunas temporais automaticamente como erros.')
    salvar(pdf,fig)

    fig=pagina('6. Engenharia de atributos e modelos','Hipóteses para testar, não decisões já validadas')
    y=bloco(fig,.84,'Modelo de aplicação','Candidatas: faixas de idade do CNPJ e capital social; contagens Serasa; indicador de negativação dos sócios; níveis hierárquicos do CNAE; segmento, natureza jurídica e fonte; indicadores de informação disponível em plataformas. Para credores, testar quantidade e segmentos, preservando repetições e tratando ausência separadamente. Confirmar disponibilidade no cadastro.')
    y=bloco(fig,y,'Modelo comportamental','Após obter data de score e janelas: quantidade de compras, dias desde última compra, intervalo entre compras, valores por faixa, ticket, número e proporção de atrasos conhecidos, e número de pedidos classificáveis. Manter contagens de suporte e indicadores de histórico incompleto. As agregações atuais de histórico completo são apenas exploração.')
    y=bloco(fig,y,'Três algoritmos para comparar','Regressão logística regularizada: referência interpretável, com encoding e escala adequados. Random Forest: captura relações não lineares e interações; controle de complexidade e raridade de grupos. XGBoost: boosting de árvores como alternativa flexível; requer dependência adicional e atenção a regularização e categorias. Nenhum foi treinado nesta etapa.')
    y=bloco(fig,y,'Protocolo de avaliação','Começar por uma referência simples e usar ROC-AUC como métrica principal, com intervalo de incerteza quando viável. Comparar também PR-AUC, calibração, precisão e recall em limiares definidos com custo de negócio. Ajustar hiperparâmetros e selecionar modelos na validação; usar o teste final uma vez. Inspecionar estabilidade temporal e desempenho por grupos com suporte suficiente.')
    y=bloco(fig,y,'Fontes metodológicas','scikit-learn: https://scikit-learn.org/stable/common_pitfalls.html\nXGBoost: https://xgboost.readthedocs.io/en/stable/python/python_api.html\nFontes dos resultados: notebooks 01 e 02 e CSVs locais; consulta documental em 01/12/2026.', largura=100)
    salvar(pdf,fig)

print(f'Relatório criado: {saida}')
