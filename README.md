# PRASO — Previsão de inadimplência

Projeto acadêmico CIN0144 — CIn/UFPE. A entrega compara regressão logística, CatBoost e Random Forest em duas finalidades: aplicação para novos clientes e comportamento para clientes com histórico. ROC-AUC é a métrica principal; outras métricas, política de revisão e limitações também são apresentadas.

## Onde começar

- [Relatório final em PDF](reports/relatorio_final_comparacao_praso.pdf) e [em Markdown](reports/relatorio_final_comparacao_praso.md).
- [Notebook 08 — comparação final](notebooks/08_comparacao_modelos.ipynb): desenvolvimento, teste isolado, limiares existentes e controle B/C.
- [Notebooks 01 a 04](notebooks/): EDA, pré-processamento e engenharia de atributos.
- [Notebook 05](notebooks/05_logistic_regression.ipynb), [06](notebooks/06_catboost.ipynb) e [07](notebooks/07_random_forest.ipynb): experimentos individuais e seus resultados históricos.

Os quadros agregados de teste, limiares, desenvolvimento e controle estão em `reports/comparacao_modelos/final/`. Os gráficos usados no relatório estão em `reports/figures/comparacao_modelos/consolidacao/`. O notebook 08 anterior à reorganização foi preservado em `notebooks/.archive/`.

## Partições e comparação

O cenário A usa dados de aplicação e não utiliza pedidos; B usa apenas aplicação nos clientes com pedidos, como controle; C acrescenta pedidos agregados por cliente à mesma população de B. A e C respondem perguntas diferentes e não devem ser misturados num ranking único.

Uma configuração por algoritmo e cenário foi escolhida pelos cinco folds de treino. Os candidatos, modelos e limiares foram registrados no [manifesto congelado](reports/comparacao_modelos/final/manifesto_congelado.json) antes da avaliação do teste. O teste foi avaliado uma vez; seus resultados não devem ser usados para ajustar modelos, calibradores ou thresholds. Uma escolha feita após observar o teste requer outra avaliação independente.

O cenário B não foi incluído no congelamento para teste. Sua comparação com C usa somente a validação de desenvolvimento, com os mesmos clientes e bootstrap pareado. O cenário C é retrospectivo: faltam as datas do score, do alvo e de disponibilidade de pagamentos. Não é possível confirmar que os clientes compraram nos 30 dias anteriores ao score nem excluir vazamento temporal.

## Decisões dos dados e limitações

- Intervalos anonimizados permanecem categorias; não se inventam idades ou valores centrais. Faixas de atraso positivas são atrasos; `(-100, 0]` significa pagamento em dia ou antecipado.
- Ausência de informações das plataformas é distinguida de zero verdadeiro por indicadores de disponibilidade. Listas ausentes de credores são vazias, preservando a indicação de ausência.
- Vocabulários, imputações, codificações e seleção são aprendidos no treinamento de cada fold. O teste não deve ser usado para reajustes.
- Os pipelines persistidos recebem atributos determinísticos e listas auxiliares construídas pelo projeto. Uma interface geral de inferência a partir dos dados brutos ainda precisa ser implementada e validada.
- A política apresentada é uma proposta acadêmica de revisão humana, não uma regra operacional aprovada. Os cortes pertencem a cada modelo e os custos dos erros não foram informados. A calibração prospectiva não está comprovada.

## Execução e privacidade

Com os arquivos brutos já disponíveis em `data/raw/`, use um ambiente virtual e instale `requirements.txt`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m jupyter notebook
```

Para regenerar a consolidação a partir dos resultados congelados já salvos, sem treinar ou calcular novas previsões:

```powershell
python -m src.modeling.consolidacao_definitiva --refresh
```

O comando arquiva a versão anterior do notebook 08 antes de recriá-lo. Os modelos ficam em `models/` e os dados em `data/`; previsões individuais de teste ficam em `reports/comparacao_modelos/final/previsoes_locais/`. Essas pastas são ignoradas pelo Git e não devem ser compartilhadas. Os CSVs e gráficos entregues são agregados e não incluem identificadores de clientes.
