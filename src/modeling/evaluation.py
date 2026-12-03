"""Métricas reutilizáveis; classe positiva 1, sem acesso ao teste."""
import numpy as np
from sklearn import metrics as m


def evaluate(y, probabilities, threshold=.5):
    y=np.asarray(y); p=np.asarray(probabilities); pred=(p>=threshold).astype(int)
    tn,fp,fn,tp=m.confusion_matrix(y,pred,labels=[0,1]).ravel()
    precision_curve,recall_curve,_=m.precision_recall_curve(y,p)
    fpr,tpr,_=m.roc_curve(y,p)
    return {'roc_auc':m.roc_auc_score(y,p), 'average_precision':m.average_precision_score(y,p), 'pr_auc':m.auc(recall_curve,precision_curve),
            'accuracy':m.accuracy_score(y,pred), 'balanced_accuracy':m.balanced_accuracy_score(y,pred),
            'precision':m.precision_score(y,pred,zero_division=0), 'recall':m.recall_score(y,pred,zero_division=0),
            'f1':m.f1_score(y,pred,zero_division=0), 'f2':m.fbeta_score(y,pred,beta=2,zero_division=0),
            'specificity':tn/(tn+fp) if tn+fp else np.nan, 'ks':float(np.max(tpr-fpr)),
            'mcc':m.matthews_corrcoef(y,pred), 'brier_score':m.brier_score_loss(y,p), 'log_loss':m.log_loss(y,p,labels=[0,1]),
            'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),'threshold':threshold}
