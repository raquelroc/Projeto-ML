"""Cria e executa notebooks da etapa 2, registrando somente resultados agregados."""
import base64
import contextlib
import io
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def md(s): return {'cell_type':'markdown','metadata':{},'source':s.strip().splitlines(keepends=True)}
def code(s): return {'cell_type':'code','metadata':{},'source':s.strip().splitlines(keepends=True),'execution_count':None,'outputs':[]}


def notebook(name, cells):
    from src.annotacoes_estudos import annotate
    cells = annotate(cells, name)
    env = {'__name__':'__main__'}
    for cell in cells:
        if cell['cell_type'] != 'code': continue
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exec(compile(''.join(cell['source']), name, 'exec'), env)
        n = sum(c['cell_type'] == 'code' and c.get('execution_count') is not None for c in cells) + 1
        cell['execution_count'] = n
        if output.getvalue(): cell['outputs'].append({'output_type':'stream','name':'stdout','text':output.getvalue().splitlines(keepends=True)})
        for num in plt.get_fignums():
            fig = plt.figure(num); b = io.BytesIO(); fig.savefig(b, format='png', bbox_inches='tight', dpi=90)
            cell['outputs'].append({'output_type':'display_data','metadata':{},'data':{'image/png':base64.b64encode(b.getvalue()).decode('ascii'),'text/plain':f'<Figura {num}>'}})
        plt.close('all')
    data={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},'nbformat':4,'nbformat_minor':4}
    (ROOT/'notebooks'/name).write_text(json.dumps(data, ensure_ascii=False, indent=1)+'\n',encoding='utf-8')


setup = '''from pathlib import Path
import sys
root = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "data_loader.py").exists()), None)
if root is None: raise FileNotFoundError("Execute a partir da raiz do projeto ou de notebooks/.")
if str(root) not in sys.path: sys.path.insert(0, str(root))
import pandas as pd
import matplotlib.pyplot as plt
from src.data_loader import load_raw, PROCESSED
from src.data_validation import validate_raw
from src.preprocessing import preprocess
plt.style.use("seaborn-v0_8-whitegrid")
pd.set_option("display.max_rows", 120)
clientes, pedidos = load_raw()'''

cells03 = [md('''# 03 — Pré-processamento

Preparação determinística, sem treino de modelo e sem alterar arquivos brutos. As faixas permanecem categorias; o preenchimento das plataformas é uma convenção da equipe, não prova de ausência de cadastro.'''),
md('''## 1. Carregamento e validação
Objetivo: conferir esquema, duplicatas, chaves, alvo, indicadores, contagens, datas e formatos dos intervalos. A validação interrompe a execução diante de inconsistências que impeçam a integração segura.'''),code(setup + '''
validacao = validate_raw(clientes, pedidos)
print("Validação:", validacao)
print("Tipos de clientes:\\n", clientes.dtypes.to_string())
print("Tipos de pedidos:\\n", pedidos.dtypes.to_string())'''),
md('''## 2. Padronização e valores ausentes
Removem-se espaços externos e normaliza-se a grafia das faixas, sem mudar limites ou calcular pontos médios. Datas são convertidas, CNAE permanece texto e indicadores de disponibilidade são criados antes do preenchimento das plataformas. Credores ausentes tornam-se listas vazias com indicador próprio. As demais ausências permanecem para investigação ou imputação futura ajustada no treino.'''),
code('''c, p = preprocess(clientes, pedidos)
comparativo = pd.DataFrame({"antes":clientes.isna().sum(), "depois":c.isna().sum()}).fillna(0).astype(int)
print("Valores ausentes por atributo cadastral:\\n", comparativo.to_string())
print("Valores ausentes em pedidos antes/depois:\\n", pd.DataFrame({"antes":pedidos.isna().sum(),"depois":p.isna().sum()}).fillna(0).astype(int).to_string())
print("Dados padronizados:", c.shape, p.shape)'''),
md('''## 3. Categóricas e atributos constantes
As faixas permanecem categóricas; idade, capital, faixas de avaliações, valores e atrasos possuem ordem natural. Município, segmento, natureza, fonte, CNAE e credores são nominais. A contagem de cardinalidade abaixo é diagnóstica, não aprende uma transformação. Agrupamento configurável de raras está disponível em `RareCategoryGrouper` e deve ser ajustado somente no treino de cada fold.'''),
code('''categoricas = ["municipio","segmento_cliente","natureza_juridica","fonte_cliente","cnae_codigo","capital_social","idade_cnpj","ifood_contagem_avaliacoes","ifood_faixa_preco","google_maps_avaliacao","google_maps_contagem_avaliacoes"]
print("Cardinalidades:\\n", c[categoricas].nunique(dropna=False).to_string())
print("UF constante:", c.uf.nunique(dropna=False) == 1, "— será excluída apenas das entradas preditivas se constante.")
print("Identificadores são preservados para junção e excluídos dos transformadores de modelos.")'''),
md('''## 4. Pedidos e faixas de atraso
`(-100, 0]` representa pagamento em dia ou antecipado; faixas estritamente positivas representam atraso. Valores ausentes e faixas ambíguas permanecem desconhecidos. As faixas originais padronizadas são preservadas.'''),
code('''print("Pedidos por situação de atraso:\\n", p.pedido_atrasado.value_counts(dropna=False).rename(index={0:"Em dia/antecipado",1:"Atrasado"}).to_string())
print("Faixas de valor:\\n", p.valor.value_counts(dropna=False).to_string())
print("Faixas de atraso:\\n", p.atraso.value_counts(dropna=False).to_string())'''),
md('''## 5. Validação final e persistência
Os arquivos tratados são gravados em `data/processed/` somente ao executar a construção completa do notebook 04. Os CSVs brutos são preservados; listas de credores são serializadas como JSON. Não há imputação estatística, codificação ou ajuste global de categorias nesta etapa.'''),
code('''print("Dimensões iniciais:", clientes.shape, pedidos.shape)
print("Dimensões tratadas:", c.shape, p.shape)
print("Atributos acrescentados:", sorted(set(c.columns)-set(clientes.columns)), sorted(set(p.columns)-set(pedidos.columns)))
print("Exclusões neste estágio: nenhuma; UF constante será removida do dataset de atributos.")
print("Tipos tratados de pedidos:\\n", p.dtypes.to_string())''')]

from src.notebook04_conteudo import construir
cells04 = construir(md, code, setup)

if __name__ == '__main__':
    import sys
    if '--only-04' not in sys.argv:
        notebook('03_preprocessing.ipynb', cells03)
    notebook('04_feature_engineering.ipynb', cells04)
