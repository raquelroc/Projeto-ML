# CatBoost — estudo em andamento

## Objetivo e protocolo
Estudo por cenário A (aplicação completa), B (aplicação pareada) e C (comportamental retrospectivo). Os folds e manifesto anteriores foram mantidos; as features e vocabulários são ajustados no treino de cada fold. O conjunto de teste não é avaliado.

## Modelo e preparação
CatBoost trata categorias nativamente; códigos e faixas permanecem como texto, numéricas não são escalonadas e ausências categóricas recebem categoria explícita. O baseline usa 500 iterações, profundidade 6, taxa 0,03, L2=3, CPU, duas threads e nenhuma reamostragem. O one-hot externo é apenas uma comparação experimental; a documentação do CatBoost recomenda o tratamento categórico nativo como padrão.

O early stopping implementado seleciona a quantidade de árvores em uma subdivisão interna do treino de cada fold e reajusta no fold completo antes da avaliação externa; sua execução ainda depende das configurações concluídas. A validação externa nunca é usada para selecionar a quantidade de árvores.

## Representação categórica
No cenário A, categorias nativas: ROC-AUC CV 0.7703 e validação 0.7681; one-hot externo: CV 0.7534 e validação 0.7532. A representação nativa tem 69 atributos, e o one-hot resulta em 668 colunas. Os ajustes finais levaram 58.7s e 5.4s, respectivamente; tempos dependem do ambiente. A comparação altera a representação, preservando os parâmetros principais, e não estabelece regra universal para outras bases.

## Profundidade das árvores
Em C, profundidade 6 do baseline: ROC-AUC CV 0.7180 e validação 0.8219; profundidade 4: CV 0.7111 e validação 0.8167. Somente a profundidade foi alterada; dois pontos não estabelecem um valor ótimo.

## Referência Dummy reutilizada
| scenario | validation_roc_auc | validation_brier_score |
| --- | --- | --- |
| A | 0.5 | 0.2152 |
| B | 0.5 | 0.1748 |
| C | 0.5 | 0.1748 |

## Execuções CatBoost concluídas
| scenario | experiment_id | cv_roc_auc_mean | cv_roc_auc_std | validation_roc_auc | validation_average_precision | validation_accuracy | validation_recall | validation_precision | validation_brier_score | validation_log_loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | A_CB01_baseline_native | 0.7703 | 0.026 | 0.7681 | 0.6281 | 0.7511 | 0.3901 | 0.679 | 0.1711 | 0.5158 |
| B | B_CB01_baseline_native | 0.617 | 0.0915 | 0.6312 | 0.3321 | 0.7658 | 0.0 | 0.0 | 0.1729 | 0.5354 |
| C | C_CB01_baseline_native | 0.718 | 0.062 | 0.8219 | 0.5681 | 0.8108 | 0.28 | 0.7 | 0.1353 | 0.4165 |
| A | A_CB02_onehot | 0.7534 | 0.0234 | 0.7532 | 0.6099 | 0.7533 | 0.3972 | 0.6829 | 0.1755 | 0.5277 |
| C | C_CB15_sem_atraso | 0.6363 | 0.0548 | 0.7163 | 0.5283 | 0.8018 | 0.12 | 1.0 | 0.1491 | 0.4753 |
| C | C_CB09_depth_4 | 0.7111 | 0.0591 | 0.8167 | 0.5524 | 0.8018 | 0.28 | 0.6364 | 0.137 | 0.4215 |
| A | A_CB05_balanced | 0.7672 | 0.0214 | 0.7625 | 0.6266 | 0.72 | 0.617 | 0.5472 | 0.1865 | 0.5501 |
| C | C_CB05_balanced | 0.7167 | 0.0671 | 0.8451 | 0.6686 | 0.8108 | 0.4 | 0.625 | 0.1233 | 0.3892 |
| A | A_CB03_rare_10 | 0.7671 | 0.0272 | 0.757 | 0.6076 | 0.7467 | 0.3901 | 0.6627 | 0.1751 | 0.5254 |
| C | C_CB03_rare_10 | 0.7264 | 0.0488 | 0.8177 | 0.5821 | 0.8108 | 0.28 | 0.7 | 0.1361 | 0.4293 |

## Execuções interrompidas ou falhas
| scenario | experiment_id | status |
| --- | --- | --- |
| B | B_CB01_baseline_native | interrompido |
A primeira tentativa de B foi interrompida para corrigir a regra da ablação sem atrasos; não gerou métricas. Uma nova execução de B foi concluída.

## Dimensionalidade, custo e balanceamento
| id | representação | atributos | dimensão_final | categóricas | árvores | tempo_final_s | classes_antes | classes_depois |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A_CB01_baseline_native | native | 69 | 69 | 15 | 500 | 58.7 | [1442, 658] | [1442, 658] |
| B_CB01_baseline_native | native | 56 | 56 | 15 | 500 | 45.9 | [359, 95] | [359, 95] |
| C_CB01_baseline_native | native | 98 | 98 | 23 | 500 | 32.1 | [359, 95] | [359, 95] |
| A_CB02_onehot | onehot | 69 | 668 | 15 | 500 | 5.4 | [1442, 658] | [1442, 658] |
| C_CB15_sem_atraso | native | 75 | 75 | 19 | 500 | 32.9 | [359, 95] | [359, 95] |
| C_CB09_depth_4 | native | 98 | 98 | 23 | 500 | 34.6 | [359, 95] | [359, 95] |
| A_CB05_balanced | native | 69 | 69 | 15 | 500 | 64.2 | [1442, 658] | [1442, 658] |
| C_CB05_balanced | native | 98 | 98 | 23 | 500 | 36.3 | [359, 95] | [359, 95] |
| A_CB03_rare_10 | native | 69 | 69 | 15 | 500 | 34.3 | [1442, 658] | [1442, 658] |
| C_CB03_rare_10 | native | 98 | 98 | 23 | 500 | 32.6 | [359, 95] | [359, 95] |

## Comparação preliminar por cenário — regressão logística e CatBoost
### Cenário A
| experiment_id | cv_roc_auc_mean | cv_roc_auc_std | validation_roc_auc | validation_average_precision | validation_accuracy | validation_balanced_accuracy | validation_precision | validation_recall | validation_f1 | validation_ks | validation_brier_score | validation_log_loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A_LR01_baseline | 0.7391 | 0.0217 | 0.774 | 0.614 | 0.7578 | 0.679 | 0.66 | 0.4681 | 0.5477 | 0.4209 | 0.1718 | 0.5242 |
| A_LR07_rare_20 | 0.7447 | 0.0261 | 0.7818 | 0.6249 | 0.7556 | 0.6697 | 0.6667 | 0.4397 | 0.5299 | 0.4497 | 0.1684 | 0.5135 |
| A_CB01_baseline_native | 0.7703 | 0.026 | 0.7681 | 0.6281 | 0.7511 | 0.653 | 0.679 | 0.3901 | 0.4955 | 0.4079 | 0.1711 | 0.5158 |
| A_CB02_onehot | 0.7534 | 0.0234 | 0.7532 | 0.6099 | 0.7533 | 0.6565 | 0.6829 | 0.3972 | 0.5022 | 0.3854 | 0.1755 | 0.5277 |
| A_CB05_balanced | 0.7672 | 0.0214 | 0.7625 | 0.6266 | 0.72 | 0.692 | 0.5472 | 0.617 | 0.58 | 0.412 | 0.1865 | 0.5501 |
| A_CB03_rare_10 | 0.7671 | 0.0272 | 0.757 | 0.6076 | 0.7467 | 0.6497 | 0.6627 | 0.3901 | 0.4911 | 0.3746 | 0.1751 | 0.5254 |

### Cenário B
| experiment_id | cv_roc_auc_mean | cv_roc_auc_std | validation_roc_auc | validation_average_precision | validation_accuracy | validation_balanced_accuracy | validation_precision | validation_recall | validation_f1 | validation_ks | validation_brier_score | validation_log_loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B_LR01_baseline | 0.5771 | 0.0673 | 0.6093 | 0.3172 | 0.7748 | 0.5567 | 0.5 | 0.16 | 0.2424 | 0.2191 | 0.1883 | 0.5964 |
| B_LR10_l2_01 | 0.6209 | 0.0658 | 0.6614 | 0.3865 | 0.7838 | 0.52 | 1.0 | 0.04 | 0.0769 | 0.4163 | 0.1649 | 0.5085 |
| B_CB01_baseline_native | 0.617 | 0.0915 | 0.6312 | 0.3321 | 0.7658 | 0.4942 | 0.0 | 0.0 | 0.0 | 0.2898 | 0.1729 | 0.5354 |

### Cenário C
| experiment_id | cv_roc_auc_mean | cv_roc_auc_std | validation_roc_auc | validation_average_precision | validation_accuracy | validation_balanced_accuracy | validation_precision | validation_recall | validation_f1 | validation_ks | validation_brier_score | validation_log_loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C_LR01_baseline | 0.6869 | 0.0581 | 0.7507 | 0.458 | 0.7838 | 0.5767 | 0.5556 | 0.2 | 0.2941 | 0.4679 | 0.1588 | 0.5407 |
| C_LR10_l2_001 | 0.7492 | 0.0543 | 0.8349 | 0.5817 | 0.8108 | 0.5942 | 0.8333 | 0.2 | 0.3226 | 0.5893 | 0.1396 | 0.4412 |
| C_LR13_tuned | 0.7533 | 0.0616 | 0.8372 | 0.5863 | 0.7748 | 0.7695 | 0.5 | 0.76 | 0.6032 | 0.5995 | 0.1849 | 0.5588 |
| C_CB01_baseline_native | 0.718 | 0.062 | 0.8219 | 0.5681 | 0.8108 | 0.6226 | 0.7 | 0.28 | 0.4 | 0.5377 | 0.1353 | 0.4165 |
| C_CB15_sem_atraso | 0.6363 | 0.0548 | 0.7163 | 0.5283 | 0.8018 | 0.56 | 1.0 | 0.12 | 0.2143 | 0.3972 | 0.1491 | 0.4753 |
| C_CB09_depth_4 | 0.7111 | 0.0591 | 0.8167 | 0.5524 | 0.8018 | 0.6167 | 0.6364 | 0.28 | 0.3889 | 0.566 | 0.137 | 0.4215 |
| C_CB05_balanced | 0.7167 | 0.0671 | 0.8451 | 0.6686 | 0.8108 | 0.6651 | 0.625 | 0.4 | 0.4878 | 0.5674 | 0.1233 | 0.3892 |
| C_CB03_rare_10 | 0.7264 | 0.0488 | 0.8177 | 0.5821 | 0.8108 | 0.6226 | 0.7 | 0.28 | 0.4 | 0.5521 | 0.1361 | 0.4293 |

As referências são apresentadas na mesma partição por cenário para contextualização preliminar, não para declarar o melhor algoritmo. Uma comparação final depende da conclusão dos estudos e do teste reservado.

## População comum e comparação pareada
CatBoost A aplicado sem retreino à validação B: ROC-AUC 0.6795, n=111. A foi treinado em população maior que B. Diferença pareada C − B de ROC-AUC: 0.1907; IC bootstrap estratificado de 95% [0.0591, 0.3275] com 1000 reamostragens. Em C, completo: ROC-AUC 0.8219; sem atributos de atraso: 0.7163. Diferença pareada 0.1056; IC 95% [0.0237, 0.2019]. A ablação não comprova ausência de vazamento nos demais atributos. C sem atrasos menos B: diferença 0.0851; IC bootstrap 95% [-0.0815, 0.2423]. O intervalo inclui zero; a vantagem não é conclusiva. Comparação retrospectiva, condicionada às configurações selecionadas; não demonstra causalidade nem validade prospectiva.

## Limitações e pendências
O cenário C é retrospectivo: não estão documentadas as datas do score, do desfecho nem da disponibilidade dos atrasos. Ordenação interna do CatBoost não resolve essa ausência. A maioria dos clientes com pedidos apresenta apenas três registros, e cinco textos de credores ultrapassam a quantidade descrita na documentação após parsing.

O estudo ainda não está completo. Tempo total medido dos baselines com cinco folds e ajuste final: A: 194.8s; B: 315.4s; C: 230.0s. A execução integral de dezenas de configurações e buscas de 30 tentativas por cenário teria custo elevado nesta CPU; por isso não foi forçada nesta etapa.
Consulte o registro central e a fila versionada para identificar os experimentos executados e pendentes. Foram estudados limiares OOF dos três baselines, com F1, F2, acurácia balanceada e metas de precisão e recall; os resultados e gráficos constam no PDF e no notebook. Outras configurações de pesos, reamostragem e categorias, profundidade, regularização, early stopping, outras ablações, seleção supervisionada, buscas amplas, calibração e interpretabilidade completa permanecem pendentes. Não há previsão, métrica ou análise de erros de teste.

## Interpretabilidade
Os cinco maiores atributos por PredictionValuesChange no baseline A foram: idade_cnpj, natureza_juridica, segmento_cliente, capital_social, fonte_cliente. A média absoluta SHAP foi calculada em 30 clientes do treino e está na escala raw score; não é efeito causal nem percentual de probabilidade.
Importância não implica causalidade e atributos correlacionados podem compartilhar importância. Uma interpretação completa, permutação e análise de interações ainda exigem estudo específico.

O pipeline persistido recebe atributos determinísticos e listas auxiliares; a interface geral de inferência a partir dos dados brutos não está pronta.

## Fontes
- [Documentação oficial: atributos categóricos](https://catboost.ai/docs/en/features/categorical-features).
- [Documentação oficial: detecção de sobreajuste](https://catboost.ai/docs/en/references/training-parameters/overfitting-detection).
- Manifesto, folds e registro locais; relatórios anteriores da regressão logística.
