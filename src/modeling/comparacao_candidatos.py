"""Comparações descritivas de modelos já registrados, sem ajustar ou prever."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def resumir_cenario(registro, escolhidos, cenario, top=3):
    """Retém os três maiores ROC-AUC, baseline e candidato, na mesma partição."""
    candidato=escolhidos[cenario]
    caminho=Path(candidato['modelo'])
    meta=json.loads((caminho.parent/'metadata.json').read_text(encoding='utf-8'))
    hashes=meta['hashes']
    rows=registro[(registro['scenario']==cenario)&(registro['algorithm']=='LogisticRegression')&
                  (registro['status']=='concluido')&registro['model_path'].notna()].copy()
    # Evita comparar versões com dados, manifesto ou implementação diferentes.
    def compativel(path):
        meta_path=Path(path).parent/'metadata.json'
        if not meta_path.exists(): return False
        return json.loads(meta_path.read_text(encoding='utf-8')).get('hashes')==hashes
    rows=rows[rows.model_path.map(compativel)].copy()
    if rows.empty: raise ValueError(f'Nenhum modelo compatível no cenário {cenario}')
    rows=rows.sort_values('created_utc').drop_duplicates('experiment_id',keep='last')
    target=rows[rows.model_path==str(caminho)]
    if len(target)!=1: raise ValueError(f'Versão selecionada de {cenario} não encontrada no registro compatível')
    top_rows=rows.nlargest(top,'validation_roc_auc')
    baseline=rows[rows.experiment_id==f'{cenario}_LR01_baseline']
    chosen=pd.concat([top_rows,baseline,target]).drop_duplicates('experiment_id').sort_values('validation_roc_auc',ascending=False)
    cols=['experiment_id','cv_roc_auc_mean','cv_roc_auc_std','validation_roc_auc','validation_average_precision',
          'validation_accuracy','validation_precision','validation_recall','validation_f1','validation_brier_score']
    out=chosen[cols].copy()
    out['selecionado'] = chosen.model_path.eq(str(caminho)).to_numpy()
    out.columns=['Experimento','CV média','CV desvio','ROC-AUC','AP','Acurácia','Precisão','Recall','F1','Brier','Selecionado']
    return out.reset_index(drop=True)


def plotar_comparacao(tabela, cenario):
    """ROC-AUC, acurácia e recall são mostrados como métricas distintas."""
    labels=[nome + (' [selecionado]' if escolhido else '') for nome,escolhido in zip(tabela.Experimento,tabela.Selecionado)]
    pos=np.arange(len(tabela)); height=.25
    fig,ax=plt.subplots(figsize=(10,max(4.4,len(tabela)*.85)))
    ax.barh(pos-height,tabela['ROC-AUC'],height=height,color='#4c72b0',label='ROC-AUC')
    ax.barh(pos,tabela['Acurácia'],height=height,color='#55a868',label='Acurácia')
    ax.barh(pos+height,tabela['Recall'],height=height,color='#c44e52',label='Recall')
    ax.set_yticks(pos,labels); ax.invert_yaxis(); ax.set_xlim(0,1)
    ax.set_xlabel('Valor na validação (0 a 1)'); ax.set_title(f'Cenário {cenario}: candidato e alternativas no mesmo conjunto de validação')
    fig.legend(loc='lower center',bbox_to_anchor=(.5,0),ncol=3)
    fig.tight_layout(rect=(0,.09,1,1)); plt.show()
