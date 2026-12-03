"""Trechos reutilizáveis do notebook sobre escolha e comparação de candidatos."""

TITULO = '## 9.4. Como escolher e comparar os candidatos?'
INTRO = '''## 9.4. Como escolher e comparar os candidatos?

**Há dois objetivos de modelagem, não três modelos finais obrigatórios.** Para novos clientes, use o candidato de aplicação do cenário **A**. Para clientes com histórico, mantenha o candidato **C** como estudo comportamental retrospectivo. O cenário **B** é uma comparação de apoio: usa os mesmos clientes de C, mas somente atributos de aplicação.

Os candidatos A e C ainda não são vencedores definitivos entre algoritmos. Os próximos estudos devem comparar CatBoost e XGBoost separadamente em cada finalidade; o conjunto de teste segue reservado para a avaliação final. O candidato C requer datas de score, alvo e disponibilidade dos atrasos para que sua validade prospectiva seja avaliada.

Os gráficos seguintes comparam, **dentro de cada cenário**, os três maiores valores de ROC-AUC de validação entre configurações concluídas, acrescentando o baseline e o candidato selecionado quando necessário. A seleção usa apenas execuções compatíveis com os hashes do candidato. A barra marca ROC-AUC, acurácia e recall como métricas diferentes; a tabela também inclui AP, precisão, F1, Brier e média/desvio da CV. Acurácia e recall usam limiar 0,5. Brier é melhor quando menor; nas demais métricas exibidas, maior é melhor.

O modelo com maior ROC-AUC de validação não precisa ser o candidato escolhido: a regra registrada também considera a média em CV. As diferenças são descritivas e sujeitas à variabilidade, seleção múltipla e, no cenário comportamental, possível vazamento temporal.'''

MUDANCA = '''<!-- comparacao-candidatos -->
**Mudança realizada nesta análise**

Não houve novo treino ou alteração dos modelos. O código lê o registro e o manifesto já salvos, filtra configurações compatíveis e compara métricas na validação. O agrupamento é feito separadamente em A, B e C, sem usar o teste.'''

NOTA_GRAFICO = '''<!-- mudancas-do-estudo -->
**Mudança realizada neste estudo**

Esta é uma comparação das métricas já salvas na validação: reúne os três maiores valores de ROC-AUC, o baseline e o candidato selecionado deste cenário, com os mesmos hashes. Nenhum modelo é treinado novamente e o teste não é usado.'''

ESTUDOS = {
    'A': ('### 9.4.1. Aplicação completa — candidatos e alternativas',
          'O candidato A atende à análise de novos clientes. Compare-o com o baseline e com as alternativas de maior ROC-AUC na mesma validação; observe também se o recall ou a acurácia mudaram.'),
    'B': ('### 9.4.2. Aplicação na população comportamental — comparação de apoio',
          'B não é obrigatório como modelo final. O WoE teve ROC-AUC de validação maior que o L2 selecionado, mas média CV menor; o L2 teve recall de apenas 4% no limiar 0,5. Isso mostra por que não se deve escolher pela acurácia ou por uma única métrica.'),
    'C': ('### 9.4.3. Comportamental retrospectivo — candidatos e alternativas',
          'O candidato C foi otimizado com atributos de pedidos e é apenas exploratório até haver cronologia suficiente. Compare suas métricas com as alternativas no mesmo conjunto; um Brier menor indica probabilidades melhores por esse critério, embora recall e ROC-AUC possam favorecer outra configuração.'),
}


def codigo(cenario):
    return f'''from src.modeling.comparacao_candidatos import resumir_cenario, plotar_comparacao
tabela_comparacao_{cenario} = resumir_cenario(registro, escolhidos, "{cenario}")
print(tabela_comparacao_{cenario}.round(4).to_string(index=False))
plotar_comparacao(tabela_comparacao_{cenario}, "{cenario}")'''


def atualizar_notebook():
    """Insere as análises preservando integralmente as células e saídas existentes."""
    import base64
    import contextlib
    import io
    import json
    from unittest.mock import patch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    from src.data_loader import ROOT

    path=ROOT/'notebooks/05_logistic_regression.ipynb'
    nb=json.loads(path.read_text(encoding='utf-8'))
    if any(''.join(c.get('source',[])).startswith(TITULO) for c in nb['cells']):
        raise ValueError('A seção de comparação já existe; preserve possíveis alterações manuais.')
    reg=pd.read_csv(ROOT/'reports/experiments/experiment_registry.csv')
    manifest=sorted((ROOT/'models/logistic_regression/champions/logistic_regression').glob('run_*/champions.json'))[-1]
    escolhidos=json.loads(manifest.read_text(encoding='utf-8'))
    env={'registro':reg,'escolhidos':escolhidos}
    count=max((c.get('execution_count') or 0 for c in nb['cells']),default=0)
    def markdown(text): return {'cell_type':'markdown','metadata':{},'source':text.strip().splitlines(keepends=True)}
    novas=[markdown(INTRO),markdown(MUDANCA)]
    for scenario in 'ABC':
        title,explanation=ESTUDOS[scenario]; novas.append(markdown(title+'\n\n'+explanation))
        novas.append(markdown(NOTA_GRAFICO))
        source=codigo(scenario); output=io.StringIO()
        with contextlib.redirect_stdout(output), patch.object(plt,'show'):
            exec(compile(source,'05_logistic_regression.ipynb','exec'),env)
        out=[{'output_type':'stream','name':'stdout','text':output.getvalue().splitlines(keepends=True)}]
        figures=list(plt.get_fignums())
        if len(figures)!=1: raise RuntimeError(f'Esperada uma figura para {scenario}; obtidas {len(figures)}')
        image=io.BytesIO(); plt.figure(figures[0]).savefig(image,format='png',bbox_inches='tight',dpi=110); png=image.getvalue(); plt.close('all')
        out.append({'output_type':'display_data','metadata':{},'data':{'image/png':base64.b64encode(png).decode('ascii'),'text/plain':'<Figura agregada>'}})
        count+=1; novas.append({'cell_type':'code','metadata':{},'source':source.splitlines(keepends=True),'execution_count':count,'outputs':out})
        folder=ROOT/'reports/figures/logistic_regression/comparacao_finais'; folder.mkdir(parents=True,exist_ok=True)
        (folder/f'comparacao_{scenario}.png').write_bytes(png)
    pos=next(i for i,c in enumerate(nb['cells']) if c['cell_type']=='markdown' and ''.join(c['source']).startswith('## 10. Conclus'))
    nb['cells'][pos:pos]=novas
    path.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    print('Seção adicionada; três gráficos e comparações na validação.')


if __name__=='__main__': atualizar_notebook()
