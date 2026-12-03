"""Tabela das versões persistidas de regressão logística, sem métricas de teste."""
import re
import pandas as pd


COLUNAS = {
    'scenario':'Cenário', 'experiment_id':'Experimento', 'algorithm':'Algoritmo',
    'status':'Status', 'versao':'Versão',
    'cv_roc_auc_mean':'ROC-AUC CV média', 'cv_roc_auc_std':'ROC-AUC CV desvio',
    'cv_average_precision_mean':'AP CV média', 'train_roc_auc':'ROC-AUC treino',
    'validation_roc_auc':'ROC-AUC validação', 'validation_average_precision':'AP validação',
    'validation_pr_auc':'PR-AUC validação', 'validation_accuracy':'Acurácia validação',
    'validation_balanced_accuracy':'Acurácia balanceada', 'validation_precision':'Precisão',
    'validation_recall':'Recall', 'validation_f1':'F1', 'validation_f2':'F2',
    'validation_specificity':'Especificidade', 'validation_ks':'KS', 'validation_mcc':'MCC',
    'validation_brier_score':'Brier', 'validation_log_loss':'Log loss',
    'validation_tn':'VN', 'validation_fp':'FP', 'validation_fn':'FN', 'validation_tp':'VP',
    'validation_threshold':'Limiar',
}


def preparar_tabela(registro):
    """Uma linha por versão persistida; não inclui Dummy ou tentativas falhas."""
    caminhos = registro['model_path'].fillna('').astype(str).str.replace('\\', '/', regex=False)
    algoritmos = registro['algorithm'].eq('LogisticRegression') | (
        registro['algorithm'].eq('CalibratedClassifierCV') & caminhos.str.contains('/logistic_regression/', regex=False)
    )
    modelos = registro[
        algoritmos
        & registro['status'].isin(['concluido', 'ressalva_convergencia'])
        & registro['model_path'].notna()
    ].copy()
    modelos['versao'] = modelos['model_path'].map(lambda p: re.split(r'[\\/]', str(p))[-2])
    modelos = modelos.reindex(columns=list(COLUNAS)).rename(columns=COLUNAS)
    return modelos.sort_values(['Cenário', 'Experimento', 'Versão']).reset_index(drop=True)


def html_tabela(tabela):
    """Permite rolar uma tabela larga sem ocultar métricas ou linhas."""
    html = tabela.round(4).to_html(index=False, na_rep='—', border=0, escape=True)
    return ('<div style="max-height:650px; overflow:auto; border:1px solid #d8dee4;">'
            + html + '</div>')


EXPLICACAO = '''### 9.3. Tabela completa dos modelos de regressão logística

Esta tabela reúne **todas as versões persistidas** de regressão logística e as variantes calibradas registradas. Cada linha é uma execução; versões diferentes do mesmo experimento aparecem separadamente. O DummyClassifier não é regressão logística, e as tentativas que falharam na persistência são apresentadas no inventário, sem serem contadas como modelos concluídos. Configurações temporárias de busca sem estimador persistido também não aparecem aqui.

As métricas de classificação, **inclusive a acurácia**, referem-se à **validação externa**, com o limiar registrado na última coluna. Os valores variam de 0 a 1; por exemplo, 0,75 de acurácia corresponde a 75%. A tabela inclui também médias e desvios de ROC-AUC da validação cruzada de treino, Average Precision (AP), PR-AUC trapezoidal, precisão, recall, F1/F2, especificidade, KS, MCC, Brier, log loss e as contagens VN, FP, FN e VP.

Um traço indica métrica não registrada, não valor zero; em particular, as variantes calibradas não têm métricas CV registradas no índice. Uma execução com `ressalva_convergencia` foi salva com aviso e deve ser interpretada com cautela. Use a barra horizontal para ver todas as colunas. Não compare diretamente cenários com populações diferentes e não escolha um modelo por uma única métrica; nenhum resultado de teste é apresentado.'''

CODIGO = '''from src.modeling.tabela_metricas import preparar_tabela, html_tabela
from IPython import get_ipython
from IPython.display import display, HTML

tabela_metricas = preparar_tabela(registro)
print(f"Modelos e versões persistidos: {len(tabela_metricas)}")
print("Métricas na escala de 0 a 1; — significa não registrada.")
html_metricas = html_tabela(tabela_metricas)
if get_ipython() is not None:
    display(HTML(html_metricas))'''
