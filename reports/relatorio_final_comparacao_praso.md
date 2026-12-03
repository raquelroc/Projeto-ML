# PRASO — Consolidação definitiva da avaliação

## Objetivo e integridade

Consolidar a avaliação dos candidatos previamente congelados para aplicação e comportamento. Não houve novo treinamento, alteração de hiperparâmetros, partições ou calibradores. O manifesto foi preservado; todas as métricas e gráficos de teste usam exclusivamente as previsões já registradas. O conjunto de teste já foi observado e não pode servir para nova seleção operacional sem outra avaliação independente.

## Duas etapas experimentais

Na experimentação individual, os folds internos e a validação separada orientaram a comparação de estratégias e a escolha de uma configuração por família e cenário. Na comparação final, as seis configurações já escolhidas são avaliadas nos mesmos clientes de teste dentro de cada cenário. As métricas de desenvolvimento aparecem apenas nesta seção; as tabelas principais seguintes usam somente teste isolado.

## Experimentação individual — CV e validação

A tabela compara o baseline com o candidato congelado de cada família. CV = média nos cinco folds; a diferença entre baseline e candidato não comprova causalidade nem elimina otimismo da seleção.

| cenario | algoritmo | baseline | baseline_cv_roc_auc | baseline_validacao_roc_auc | candidato | candidato_cv_roc_auc | candidato_cv_desvio | candidato_validacao_roc_auc | mudanca_principal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | Regressão logística | A_LR01_baseline | 0.7391 | 0.7740 | A_LR12_woe | 0.7520 | 0.0147 | 0.7794 | WoE supervisionado por fold |
| A | CatBoost | A_CB01_baseline_native | 0.7703 | 0.7681 | A_CB01_baseline_native | 0.7703 | 0.0260 | 0.7681 | Baseline nativo mantido |
| A | Random Forest | A_RF01_baseline | 0.7335 | 0.7169 | A_RF20_tuning_03 | 0.7542 | 0.0274 | 0.7455 | Busca aleatória conjunta |
| C | Regressão logística | C_LR01_baseline | 0.6869 | 0.7507 | C_LR13_tuned | 0.7533 | 0.0616 | 0.8372 | Busca aleatória L2, pesos e frequência |
| C | CatBoost | C_CB01_baseline_native | 0.7180 | 0.8219 | C_CB03_rare_10 | 0.7264 | 0.0488 | 0.8177 | Agrupamento de categorias raras (mínimo 10) |
| C | Random Forest | C_RF01_baseline | 0.7045 | 0.7774 | C_RF20_tuning_19 | 0.7393 | 0.0537 | 0.8098 | Busca aleatória conjunta |

## Referência OOF dos candidatos no desenvolvimento

Previsões fora do fold do treino, classificadas com 0,5; elas não são teste. Para modelos escolhidos após busca, OOF não é totalmente aninhado à seleção.

| cenario | algoritmo | modelo | particao | limiar | roc_auc | precision | recall | f1 | brier_score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | Regressão logística | A_LR12_woe | treino OOF — desenvolvimento | 0.5000 | 0.7509 | 0.6238 | 0.4058 | 0.4917 | 0.1789 |
| A | CatBoost | A_CB01_baseline_native | treino OOF — desenvolvimento | 0.5000 | 0.7695 | 0.6372 | 0.4058 | 0.4958 | 0.1732 |
| A | Random Forest | A_RF20_tuning_03 | treino OOF — desenvolvimento | 0.5000 | 0.7525 | 0.6562 | 0.3161 | 0.4267 | 0.1782 |
| C | Regressão logística | C_LR13_tuned | treino OOF — desenvolvimento | 0.5000 | 0.7476 | 0.3742 | 0.6105 | 0.4640 | 0.2035 |
| C | CatBoost | C_CB03_rare_10 | treino OOF — desenvolvimento | 0.5000 | 0.7265 | 0.5385 | 0.1474 | 0.2314 | 0.1505 |
| C | Random Forest | C_RF20_tuning_19 | treino OOF — desenvolvimento | 0.5000 | 0.7351 | 0.0000 | 0.0000 | 0.0000 | 0.1526 |

## Estratégias e evolução

Regressão logística: WoE no cenário A e busca L2/pesos no C, preservando interpretabilidade dos coeficientes condicionada às transformações. CatBoost: tratamento nativo de categorias e agrupamento de raras em C; o baseline nativo A permaneceu candidato. Random Forest: busca aleatória conjunta de complexidade e representação. Os detalhes individuais permanecem nos notebooks 05, 06 e 07; não há novo treinamento nesta etapa.

## Como ler a comparação final

ROC-AUC é a métrica principal da atividade. Average Precision resume precisão e recall; Brier e log loss medem qualidade probabilística e são melhores quanto menores. Acurácia, balanced accuracy, precisão, recall, especificidade, F1 e F2 dependem do limiar 0,5. KS mede a maior separação entre as distribuições acumuladas. Os melhores valores pontuais em cada linha estão destacados, sem atribuir superioridade estatística.

## Comparação final — cenário A

aplicação: novos clientes. Os três candidatos foram avaliados nos mesmos 450 clientes do teste, incluindo 141 inadimplentes. Os valores abaixo usam exclusivamente o teste; os limiares individuais aparecem em seção separada.

## Tabela consolidada do teste — cenário A

Melhor resultado pontual em negrito/destaque; Brier e log loss menores são melhores. Classificação usa threshold 0,5.

| Métrica | Regressão logística | CatBoost | Random Forest |
|---|---:|---:|---:|
| ROC-AUC | 0.7440 | 0.7627 | **0.7780** |
| Average Precision | 0.5633 | 0.6023 | **0.6121** |
| Acurácia | 0.7067 | 0.7289 | **0.7533** |
| Balanced Accuracy | 0.6206 | 0.6329 | **0.6565** |
| Precisão | 0.5446 | 0.6092 | **0.6829** |
| Recall | 0.3901 | 0.3759 | **0.3972** |
| Especificidade | 0.8511 | 0.8900 | **0.9159** |
| F1-score | 0.4545 | 0.4649 | **0.5022** |
| F2-score | 0.4135 | 0.4071 | **0.4334** |
| Brier Score | 0.1814 | 0.1742 | **0.1731** |
| Log Loss | 0.5408 | 0.5224 | **0.5202** |
| KS Statistic | 0.4033 | **0.4356** | 0.4242 |

## Barras comparativas — cenário A

ROC-AUC, AP, acurácia balanceada e F1 têm significados distintos; F1 e acurácia balanceada usam 0,5.

![Barras comparativas — cenário A](figures/comparacao_modelos/consolidacao/barras_A.png)

## Curvas ROC e precisão–recall — cenário A

Curvas calculadas com os escores congelados do mesmo conjunto de teste. AP não é sinônimo de área trapezoidal sob a curva.

![Curvas ROC e precisão–recall — cenário A](figures/comparacao_modelos/consolidacao/curvas_A.png)

## Matrizes de confusão — cenário A

Linhas são classes reais, colunas são previsões; 1 indica inadimplência. Todos os três usam o limiar 0,5.

![Matrizes de confusão — cenário A](figures/comparacao_modelos/consolidacao/confusao_A.png)

## Curvas de calibração — cenário A

Grupos formados por quantis, sem ajustar calibrador no teste. Distância da diagonal sugere desalinhamento; em C, os 18 inadimplentes tornam as taxas instáveis.

![Curvas de calibração — cenário A](figures/comparacao_modelos/consolidacao/calibracao_A.png)

## Distribuição dos escores por classe — cenário A

A altura representa a proporção dentro de cada classe, não a contagem absoluta nem a proporção de inadimplentes em cada faixa. Sobreposição indica casos difíceis de separar.

![Distribuição dos escores por classe — cenário A](figures/comparacao_modelos/consolidacao/escores_A.png)

## Lift e gains — cenário A

Os clientes são priorizados por escore decrescente; empates são mantidos juntos. Gains mostra a fração acumulada de inadimplentes; lift compara essa captura com priorização aleatória. Não é lucro estimado.

![Lift e gains — cenário A](figures/comparacao_modelos/consolidacao/lift_gains_A.png)

## Diferenças pareadas de ROC-AUC — cenário A

Ponto = diferença entre dois modelos; linha = IC bootstrap estratificado de 95% com 1.000 reamostragens. Intervalo que cruza zero não demonstra igualdade nem superioridade estatística.

![Diferenças pareadas de ROC-AUC — cenário A](figures/comparacao_modelos/consolidacao/ic_A.png)

## Comparação final — cenário C

comportamento: clientes com histórico. Os três candidatos foram avaliados nos mesmos 99 clientes do teste, incluindo 18 inadimplentes. Os valores abaixo usam exclusivamente o teste; os limiares individuais aparecem em seção separada.

## Tabela consolidada do teste — cenário C

Melhor resultado pontual em negrito/destaque; Brier e log loss menores são melhores. Classificação usa threshold 0,5.

| Métrica | Regressão logística | CatBoost | Random Forest |
|---|---:|---:|---:|
| ROC-AUC | 0.8093 | 0.8038 | **0.8134** |
| Average Precision | 0.4920 | **0.5334** | 0.4944 |
| Acurácia | 0.7071 | **0.8283** | 0.8182 |
| Balanced Accuracy | **0.7130** | 0.6142 | 0.5000 |
| Precisão | 0.3514 | **0.5556** | 0.0000 |
| Recall | **0.7222** | 0.2778 | 0.0000 |
| Especificidade | 0.7037 | 0.9506 | **1.0000** |
| F1-score | **0.4727** | 0.3704 | 0.0000 |
| F2-score | **0.5963** | 0.3086 | 0.0000 |
| Brier Score | 0.1973 | **0.1198** | 0.1336 |
| Log Loss | 0.5788 | **0.3771** | 0.4271 |
| KS Statistic | 0.4938 | 0.5185 | **0.5494** |

## Barras comparativas — cenário C

ROC-AUC, AP, acurácia balanceada e F1 têm significados distintos; F1 e acurácia balanceada usam 0,5.

![Barras comparativas — cenário C](figures/comparacao_modelos/consolidacao/barras_C.png)

## Curvas ROC e precisão–recall — cenário C

Curvas calculadas com os escores congelados do mesmo conjunto de teste. AP não é sinônimo de área trapezoidal sob a curva.

![Curvas ROC e precisão–recall — cenário C](figures/comparacao_modelos/consolidacao/curvas_C.png)

## Matrizes de confusão — cenário C

Linhas são classes reais, colunas são previsões; 1 indica inadimplência. Todos os três usam o limiar 0,5.

![Matrizes de confusão — cenário C](figures/comparacao_modelos/consolidacao/confusao_C.png)

## Curvas de calibração — cenário C

Grupos formados por quantis, sem ajustar calibrador no teste. Distância da diagonal sugere desalinhamento; em C, os 18 inadimplentes tornam as taxas instáveis.

![Curvas de calibração — cenário C](figures/comparacao_modelos/consolidacao/calibracao_C.png)

## Distribuição dos escores por classe — cenário C

A altura representa a proporção dentro de cada classe, não a contagem absoluta nem a proporção de inadimplentes em cada faixa. Sobreposição indica casos difíceis de separar.

![Distribuição dos escores por classe — cenário C](figures/comparacao_modelos/consolidacao/escores_C.png)

## Lift e gains — cenário C

Os clientes são priorizados por escore decrescente; empates são mantidos juntos. Gains mostra a fração acumulada de inadimplentes; lift compara essa captura com priorização aleatória. Não é lucro estimado.

![Lift e gains — cenário C](figures/comparacao_modelos/consolidacao/lift_gains_C.png)

## Diferenças pareadas de ROC-AUC — cenário C

Ponto = diferença entre dois modelos; linha = IC bootstrap estratificado de 95% com 1.000 reamostragens. Intervalo que cruza zero não demonstra igualdade nem superioridade estatística.

![Diferenças pareadas de ROC-AUC — cenário C](figures/comparacao_modelos/consolidacao/ic_C.png)

## Limiares individuais previamente definidos

A tabela seguinte aplica ao teste apenas cortes já registrados antes de sua abertura ou contidos no manifesto congelado. Objetivos F1, F2 e metas foram definidos no treino OOF; não se procurou nenhum limiar no teste. A data de modificação local é evidência de anterioridade, mas não um carimbo criptográfico independente. Os cortes da política constam do manifesto e têm sua integridade verificada pelo hash registrado. OOF de modelos escolhidos por busca não é totalmente aninhado.

## Comparação com cortes anteriores ao teste

Limiar, métricas e contagens no teste. Nem todas as combinações modelo/meta possuem limiar elegível; consulte o inventário de elegibilidade.

| cenario | algoritmo | modelo | criterio | limiar | accuracy | precision | recall | specificity | f1 | f2 | tp | fp | fn | tn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | CatBoost | A_CB01_baseline_native | F1 máximo | 0.3000 | 0.6978 | 0.5126 | 0.7234 | 0.6861 | 0.6000 | 0.6684 | 102 | 97 | 39 | 212 |
| A | CatBoost | A_CB01_baseline_native | F2 máximo | 0.1500 | 0.5222 | 0.3879 | 0.9078 | 0.3463 | 0.5435 | 0.7159 | 128 | 202 | 13 | 107 |
| A | CatBoost | A_CB01_baseline_native | Recall mínimo 70% | 0.3100 | 0.7000 | 0.5155 | 0.7092 | 0.6958 | 0.5970 | 0.6596 | 100 | 94 | 41 | 215 |
| A | CatBoost | A_CB01_baseline_native | Recall mínimo 80% | 0.2300 | 0.6511 | 0.4683 | 0.8369 | 0.5663 | 0.6005 | 0.7230 | 118 | 134 | 23 | 175 |
| A | CatBoost | A_CB01_baseline_native | Precisão mínima 50% | 0.2800 | 0.6911 | 0.5049 | 0.7376 | 0.6699 | 0.5994 | 0.6753 | 104 | 102 | 37 | 207 |
| A | CatBoost | A_CB01_baseline_native | Precisão mínima 60% | 0.4500 | 0.7200 | 0.5688 | 0.4397 | 0.8479 | 0.4960 | 0.4606 | 62 | 47 | 79 | 262 |
| C | Regressão logística | C_LR13_tuned | F1 máximo | 0.5500 | 0.8081 | 0.4762 | 0.5556 | 0.8642 | 0.5128 | 0.5376 | 10 | 11 | 8 | 70 |
| C | Regressão logística | C_LR13_tuned | F2 máximo | 0.4500 | 0.6364 | 0.3200 | 0.8889 | 0.5802 | 0.4706 | 0.6557 | 16 | 34 | 2 | 47 |
| C | Regressão logística | C_LR13_tuned | Recall mínimo 80% | 0.4500 | 0.6364 | 0.3200 | 0.8889 | 0.5802 | 0.4706 | 0.6557 | 16 | 34 | 2 | 47 |
| A | Random Forest | A_RF20_tuning_03 | F1 máximo | 0.3400 | 0.6844 | 0.4976 | 0.7234 | 0.6667 | 0.5896 | 0.6632 | 102 | 103 | 39 | 206 |
| C | Random Forest | C_RF20_tuning_19 | F1 máximo | 0.2100 | 0.6465 | 0.3333 | 0.9444 | 0.5802 | 0.4928 | 0.6911 | 17 | 34 | 1 | 47 |
| C | Regressão logística | C_LR13_tuned | Precisão mínima 60% | 0.6600 | 0.8081 | 0.4444 | 0.2222 | 0.9383 | 0.2963 | 0.2469 | 4 | 5 | 14 | 76 |

## Random Forest comportamental e limiar

No padrão 0,5, a floresta comportamental teve ROC-AUC 0,8134, mas não classificou nenhum cliente como inadimplente: recall zero. Com o limiar F1 OOF previamente registrado de 0.21, no teste encontrou 17 dos 18 inadimplentes (recall 0.9444), com precisão 0.3333 e 34 falsos positivos. É uma troca operacional diferente, não um novo ajuste no teste nem uma política aprovada.

## Limiares não disponíveis

Não foram encontrados cortes anteriores ao teste para todas as metas dos seis modelos. Em particular, o candidato logístico de aplicação e o CatBoost comportamental não possuem, nos registros auditados, limiares elegíveis para as metas solicitadas; para os candidatos Random Forest foi encontrado apenas o limiar F1. O inventário completo está no CSV de limiares. Não se substituem ausências por limiares recalculados no teste. Treino/OOF e validação permanecem nos artefatos dos estudos individuais.

## Cenário B — controle no desenvolvimento

Nenhum candidato B foi incluído no manifesto anterior ao teste; por isso B não é avaliado ou previsto no teste nesta consolidação. Para investigar o acréscimo de pedidos, comparamos os baselines B e C de cada algoritmo nos mesmos clientes de validação, separadamente da comparação final. Os 111 clientes incluem 25 inadimplentes. A contribuição é associativa e retrospectiva; os dados comportamentais podem sofrer vazamento temporal.

## Comparação pareada B e C na validação

Delta = ROC-AUC de C menos ROC-AUC de B. Intervalos bootstrap pareados estratificados com 1.000 reamostragens. Não são métricas do teste.

| algoritmo | modelo_B | modelo_C | delta_C_menos_B | ic95_inferior | ic95_superior | n | positivos | particao |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LogisticRegression | B_LR01_baseline | C_LR01_baseline | 0.1414 | 0.0107 | 0.2642 | 111 | 25 | validação desenvolvimento |
| CatBoostClassifier | B_CB01_baseline_native | C_CB01_baseline_native | 0.1907 | 0.0512 | 0.3275 | 111 | 25 | validação desenvolvimento |
| RandomForestClassifier | B_RF01_baseline | C_RF01_baseline | 0.2535 | 0.0914 | 0.4070 | 111 | 25 | validação desenvolvimento |

## Leitura dos algoritmos no teste

Random Forest teve a maior ROC-AUC pontual em ambos os cenários. Em A, apresentou os melhores valores em 11 das 12 métricas listadas; a exceção foi KS, maior no CatBoost. Em C, o CatBoost teve o maior Average Precision e os menores Brier e log loss; a regressão logística teve maior recall e F1 em 0,5. Essas constatações descrevem os candidatos e este teste, não demonstram superioridade estatística.

## Conclusão e decisão preservada

Discriminação: Random Forest teve maior ROC-AUC pontual em A e C; os seis intervalos pareados incluem zero. Qualidade probabilística: Random Forest teve menores Brier e log loss em A; CatBoost teve menores valores em C. Identificação de inadimplentes em 0,5: Random Forest teve maior recall em A e regressão logística em C. A e C não são comparáveis entre si como um ranking, pois usam populações e dados diferentes.

## Política congelada e limites de uso

Os candidatos congelados para a entrega continuam sendo CatBoost A e regressão logística C. A política acadêmica anterior mantém os cortes A: 0,23 e 0,45; C: 0,45 e 0,66, com revisão humana e sem recusa automática. A precisão do corte superior no teste foi 0,5688 em A e 0,4444 em C, abaixo da meta experimental de 60%. O destaque do Random Forest no teste não constitui nova seleção operacional validada.

## Limitações e requisitos

O cenário C é retrospectivo: faltam data do score, janela do alvo e confirmação da disponibilidade dos atrasos. Não é possível verificar o requisito de cliente ativo por compra nos 30 dias anteriores. Em C o teste tem apenas 99 clientes, dos quais 18 inadimplentes. As pontuações podem precisar de calibração; os pipelines ainda dependem das features determinísticas e listas auxiliares. Custos financeiros e capacidade de revisão não foram fornecidos. São necessários dados temporais novos e avaliação independente antes do uso operacional.

## Testes e verificação da entrega

Na revisão desta versão, passaram 39 testes automatizados existentes e três verificações específicas da consolidação. Também foram conferidos o hash do manifesto, os hashes dos oito modelos congelados, o alinhamento das previsões por cliente e as métricas salvas; os 12 cortes exibidos foram confrontados com seus registros anteriores e não há previsões de teste do cenário B. Os diretórios de testes foram removidos após a execução, conforme solicitado.

## Reprodutibilidade

Os quadros agregados e a auditoria de limiares ficam em reports/comparacao_modelos/final/. O manifesto congelado e os modelos intermediários são preservados. As previsões individuais ficam apenas na área local protegida por .gitignore. Nenhum threshold ou calibrador foi ajustado com o teste.

