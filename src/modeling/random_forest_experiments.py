"""Fila versionada de Random Forest, cinco folds fixos e teste reservado."""
import argparse
import json
import os
import platform
import time
from datetime import datetime,timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from src.data_loader import ROOT
from .catboost_experiments import atomic_append
from .catboost_model import fold_indices,sha256
from .data_preparation import load_scenarios
from .evaluation import evaluate
from .random_forest_model import ForestPipeline

FOLDS=ROOT/'reports/experiments/logistic_regression'
RUNS=ROOT/'reports/experiments/random_forest'
MODELS=ROOT/'models/random_forest'
GROUPS={'A':'application','B':'control','C':'behavioral'}


def plan():
    out=[]
    def add(s,name,cfg,hypothesis,priority='complementar'):
        out.append(dict(id=f'{s}_{name}',scenario=s,config=cfg,hipotese=hypothesis,justificativa=hypothesis,referencia=f'{s}_RF01_baseline',prioridade=priority,dependencias=[] if name=='RF01_baseline' else [f'{s}_RF01_baseline'],tempo_estimado='a medir',status='pendente'))
    for s in 'ABC': add(s,'RF01_baseline',{},'Referência One-Hot com 300 árvores e sem pesos.','essencial')
    for s in 'AC':
        add(s,'RF02_rare_10',{'min_frequency':10},'Agrupar categorias raras melhora a generalização?','essencial')
        add(s,'RF03_frequency',{'representation':'frequency'},'Frequências reduzem dimensionalidade sem perda excessiva?','essencial')
        add(s,'RF04_target',{'representation':'target'},'Target encoding com cross-fitting melhora a discriminação?','essencial')
        add(s,'RF06_balanced',{'rf_params':{'class_weight':'balanced'}},'Pesos de classe alteram discriminação e decisões?','essencial')
    add('C','RF15_sem_atraso',{'feature_set':'sem_atraso'},'Qual a dependência dos atributos de atraso e pagamento?','essencial')
    for s in 'AC': add(s,'RF16_balanced_forest',{'variant':'balanced_forest'},'Amostragem interna em cada árvore melhora o compromisso entre discriminação e probabilidades?')
    for s in 'AC':
        for fraction in (.5,.75): add(s,f'RF17_select_{int(fraction*100)}',{'variant':'selected','select_fraction':fraction},'Seleção supervisionada dentro do fold melhora generalização?')
    for group in ('frequencia','valores','intervalos','pagamentos'): add('C',f'RF15_grupo_{group}',{'variant':'group','input_group':group},'Qual a contribuição do grupo comportamental em conjunto com aplicação?')
    for group in ('cnae_divisao','cnae_grupo','cnae_classe','cnae_subclasse'): add('A',f'RF15_{group}',{'variant':'group','input_group':group},'Qual o efeito do nível hierárquico de CNAE?')
    for s in 'AC':
        for n in (5,20): add(s,f'RF02_rare_{n}',{'min_frequency':n},f'Qual o efeito do mínimo de frequência {n}?')
        for n in (100,200,500,800,1000): add(s,f'RF07_trees_{n}',{'rf_params':{'n_estimators':n}},'Quantas árvores são necessárias para estabilizar?')
        for n in (3,5,8,12,20): add(s,f'RF08_depth_{n}',{'rf_params':{'max_depth':n}},'Qual o efeito da profundidade?')
        for n in (2,5,10,20): add(s,f'RF09_leaf_{n}',{'rf_params':{'min_samples_leaf':n}},'Folhas maiores melhoram generalização?')
        for n in (5,10,20): add(s,f'RF10_split_{n}',{'rf_params':{'min_samples_split':n}},'Qual o efeito da divisão mínima?')
        for n in ('log2',.3,.5,1.0): add(s,f'RF11_features_{str(n).replace(".","")}',{'rf_params':{'max_features':n}},'Como a diversidade das árvores afeta o resultado?')
        for n in (.5,.7,.9): add(s,f'RF12_samples_{str(n).replace(".","")}',{'rf_params':{'max_samples':n}},'Qual o efeito da amostragem bootstrap?')
        add(s,'RF12_no_bootstrap',{'rf_params':{'bootstrap':False}},'Qual o efeito de desabilitar bootstrap?')
        for n in ('entropy','log_loss'): add(s,f'RF13_{n}',{'rf_params':{'criterion':n}},'Qual o efeito do critério de divisão?')
        for name,weight in [('balanced_subsample','balanced_subsample'),('weight_15',[1,1.5]),('weight_2',[1,2]),('weight_3',[1,3])]: add(s,f'RF06_{name}',{'rf_params':{'class_weight':weight}},'Qual o efeito de pesos de classe alternativos?')
        for mode in ('over','under'): add(s,f'RF14_{mode}',{'sampling':mode,'ratio':.75},'Reamostragem aplicada somente no ajuste do fold ajuda?')
        for group in ('reduzido','sem_digital','sem_credores'): add(s,f'RF15_{group}',{'feature_set':group},'Qual o efeito da remoção deste grupo de atributos?')
    for name,cfg in [('RF06_balanced',{'rf_params':{'class_weight':'balanced'}}),('RF09_leaf_5',{'rf_params':{'min_samples_leaf':5}}),('RF02_rare_10',{'min_frequency':10}),('RF03_frequency',{'representation':'frequency'}),('RF04_target',{'representation':'target'})]: add('B',name,cfg,'Controle pareado com a mesma intervenção em C.')
    # Busca pré-gerada e determinística: não se adapta à validação externa.
    for s,count in [('A',25),('C',25),('B',8)]:
        rng=np.random.RandomState({'A':172,'B':173,'C':174}[s]); seen=set()
        while len(seen)<count:
            choice=lambda x: x[int(rng.randint(len(x)))]
            boot=choice([True,False]); representation=choice(['onehot','target','frequency'])
            params={'n_estimators':choice([200,300,500]),'max_depth':choice([5,8,12,None]),'min_samples_split':choice([2,5,10]),'min_samples_leaf':choice([1,2,5,10]),'max_features':choice(['sqrt','log2',.3,.5]),'criterion':choice(['gini','entropy']),'bootstrap':boot,'class_weight':choice([None,'balanced','balanced_subsample'])}
            if boot: params['max_samples']=choice([None,.7,.9])
            cfg={'representation':representation,'rf_params':params}
            key=json.dumps(cfg,sort_keys=True)
            if key in seen: continue
            seen.add(key); add(s,f'RF20_tuning_{len(seen):02d}',cfg,'Busca conjunta pré-gerada: comparar em ROC-AUC dos folds, sem adaptar à validação externa.','condicional')
    return out


def checkpoint(state):
    directory=RUNS/'checkpoints'; directory.mkdir(parents=True,exist_ok=True)
    with (directory/f'{time.time_ns()}_{os.getpid()}.json').open('x',encoding='utf8') as f: json.dump(state,f,ensure_ascii=False,indent=2,default=str)


def previous():
    for p in sorted((RUNS/'checkpoints').glob('*.json'),reverse=True):
        try: return json.loads(p.read_text(encoding='utf8'))
        except (OSError,json.JSONDecodeError): continue
    return {}


def signature(item,hashes,fold_hash):
    sig={'config':item['config'],'hashes':hashes,'fold_sha256':fold_hash,'model_sha256':sha256(ROOT/'src/modeling/random_forest_model.py'),'sklearn':sklearn.__version__,'python':platform.python_version()}
    if item['config'].get('variant')=='balanced_forest':
        import imblearn
        sig.update(balanced_sha256=sha256(ROOT/'src/modeling/random_forest_balanced.py'),imblearn=imblearn.__version__)
    if item['config'].get('variant')=='selected': sig['selector_sha256']=sha256(ROOT/'src/modeling/random_forest_selection.py')
    if item['config'].get('variant')=='group': sig.update(group_sha256=sha256(ROOT/'src/modeling/random_forest_groups.py'),group_rules_sha256=sha256(ROOT/'src/modeling/catboost_groups.py'))
    return sig


def verify(path,item,sig,data):
    try:
        meta=json.loads((path/'metadata.json').read_text(encoding='utf8'))
        if meta['signature']!=sig or meta['status']!='concluido': return False
        for f in ('pipeline.joblib','parameters.json','metrics.json','cv_results.csv','feature_names.json','validacao_probabilidades.csv','treino_probabilidades_oof.csv'): 
            if not (path/f).exists(): return False
        cv=pd.read_csv(path/'cv_results.csv'); val=pd.read_csv(path/'validacao_probabilidades.csv'); oof=pd.read_csv(path/'treino_probabilidades_oof.csv'); s=item['scenario']
        if len(cv)!=5 or set(cv.fold)!={1,2,3,4,5} or set(val.id_cliente)!=set(data[s]['validacao']['ids']) or set(oof.id_cliente)!=set(data[s]['treino']['ids']): return False
        model=joblib.load(path/'pipeline.joblib'); p=model.predict_proba(data[s]['validacao']['X'])[:,1]
        compare=pd.DataFrame({'id_cliente':data[s]['validacao']['ids'],'p':p}).merge(val,on='id_cliente',validate='one_to_one')
        return bool(np.allclose(compare.p,compare.probabilidade,atol=1e-10))
    except Exception: return False


def fit_item(item,data,hashes,fold_hash,sig):
    scenario=item['scenario']; cfg=item['config']; train=data[scenario]['treino']; val=data[scenario]['validacao']; X=train['X']; y=train['y']
    folds=fold_indices(train['ids'],scenario,FOLDS/f'folds_{scenario}.csv'); oof=np.full(len(y),np.nan); results=[]; start=time.perf_counter()
    def make_model():
        if cfg.get('variant')=='balanced_forest':
            from .random_forest_balanced import BalancedForestPipeline
            return BalancedForestPipeline(cfg)
        if cfg.get('variant')=='selected':
            from .random_forest_selection import SelectedForestPipeline
            return SelectedForestPipeline(cfg)
        if cfg.get('variant')=='group':
            from .random_forest_groups import GroupForestPipeline
            return GroupForestPipeline(cfg)
        return ForestPipeline(cfg)
    for i,(a,b) in enumerate(folds,1):
        model=make_model(); now=time.perf_counter(); model.fit(X.iloc[a],y.iloc[a]); elapsed=time.perf_counter()-now
        p=model.predict_proba(X.iloc[b])[:,1]; oof[b]=p; results.append({'fold':i,'tempo_treino':elapsed,'n_atributos':model.n_features_,**evaluate(y.iloc[b],p)})
        print('FOLD',item['id'],i,'de 5;',round(elapsed,1),'s',flush=True)
    model=make_model(); now=time.perf_counter(); model.fit(X,y); final_time=time.perf_counter()-now
    now=time.perf_counter(); pv=model.predict_proba(val['X'])[:,1]; inference=time.perf_counter()-now
    # Target encoding usa cross-fitting no ajuste; métricas in-sample e OOB são diagnósticos exploratórios.
    pt=model.predict_proba(X)[:,1]; metrics={'treino':evaluate(y,pt),'oof_treino':evaluate(y,oof),'validacao':evaluate(val['y'],pv),'tempo_total_segundos':time.perf_counter()-start,'tempo_ajuste_final_segundos':final_time,'tempo_inferencia_validacao_segundos':inference}
    if model.model_.bootstrap and not cfg.get('sampling'):
        op=model.model_.oob_decision_function_; good=np.isfinite(op).all(axis=1)&(op.sum(axis=1)>0)
        metrics['oob']={'validos':int(good.sum()),'sem_previsao':int((~good).sum()),'score_padrao':float(model.model_.oob_score_),**evaluate(np.asarray(y)[good],op[good,1])}
    folder=MODELS/GROUPS[scenario]/item['id']; folder.mkdir(parents=True,exist_ok=True); number=1
    while (folder/f'run_{number:03d}').exists(): number+=1
    dest=folder/f'run_{number:03d}'; dest.mkdir(); joblib.dump(model,dest/'pipeline.joblib')
    cv=pd.DataFrame(results); cv.to_csv(dest/'cv_results.csv',index=False)
    pd.DataFrame({'id_cliente':val['ids'],'alvo':val['y'],'probabilidade':pv}).to_csv(dest/'validacao_probabilidades.csv',index=False)
    pd.DataFrame({'id_cliente':train['ids'],'alvo':y,'probabilidade_oof':oof}).to_csv(dest/'treino_probabilidades_oof.csv',index=False)
    def write(name,obj): (dest/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str),encoding='utf8')
    write('parameters.json',{'config':cfg,'random_forest':model.model_.get_params()}); write('metrics.json',metrics)
    feature_names=model.matrix_.get_feature_names_out()
    if hasattr(model,'selector_'): feature_names=feature_names[model.selector_.get_support()]
    write('feature_names.json',feature_names.tolist())
    trees=model.model_.estimators_; metadata={'status':'concluido','experiment_id':item['id'],'scenario':scenario,'signature':sig,'hipotese':item['hipotese'],'referencia':item['referencia'],'n_atributos':model.n_features_,'contagens_antes':model.original_class_counts_,'contagens_apos':model.resampled_class_counts_,'profundidade_media':float(np.mean([t.tree_.max_depth for t in trees])),'folhas_media':float(np.mean([t.tree_.n_leaves for t in trees])),'tamanho_bytes':(dest/'pipeline.joblib').stat().st_size,'created_utc':datetime.now(timezone.utc).isoformat(),'oob_aviso':'Exploratório; transformações aprendidas antes do bootstrap e target encoding podem comprometer independência.'}
    write('metadata.json',metadata)
    row={'experiment_id':item['id'],'scenario':scenario,'algorithm':'RandomForestClassifier','config':json.dumps(cfg,ensure_ascii=False,sort_keys=True),'cv_roc_auc_mean':float(cv.roc_auc.mean()),'cv_roc_auc_std':float(cv.roc_auc.std()),'cv_average_precision_mean':float(cv.average_precision.mean()),'train_roc_auc':metrics['treino']['roc_auc'],**{'validation_'+k:v for k,v in metrics['validacao'].items()},'model_path':str(dest/'pipeline.joblib'),'status':'concluido','manifest_sha256':hashes['manifest_sha256'],'created_utc':metadata['created_utc']}
    atomic_append(row); print('CONCLUIDO',item['id'],'CV',round(cv.roc_auc.mean(),4),'VAL',round(metrics['validacao']['roc_auc'],4),'s',round(metrics['tempo_total_segundos'],1),flush=True)
    return dest


def run(only=None,max_new=None,audit_only=False):
    data,hashes=load_scenarios(); old={x['id']:x for x in previous().get('items',[])}; items=plan()
    for item in items:
        x=old.get(item['id'])
        if x and x['config']==item['config']: item.update(x)
        if item['status']=='em_execucao': item.update(status='pendente',observacao='Interrompido; retomada do início da configuração.')
    state={'items':items,'hashes_dados':hashes}; count=0
    if only and set(only)-{i['id'] for i in items}: raise ValueError('Identificadores desconhecidos')
    for item in items:
        if only and item['id'] not in only: continue
        s=item['scenario']; fold_hash=sha256(FOLDS/f'folds_{s}.csv'); sig=signature(item,hashes,fold_hash); folder=MODELS/GROUPS[s]/item['id']; found=None
        for path in sorted(folder.glob('run_*'),reverse=True):
            if verify(path,item,sig,data): found=path; break
        if found: item.update(status='concluido',artefato=str(found),observacao='Artefato e previsões verificados'); checkpoint(state); print('VALIDADO',item['id'],flush=True); continue
        item['status']='pendente'
        if audit_only or (max_new is not None and count>=max_new): continue
        item.update(status='em_execucao',inicio_utc=datetime.now(timezone.utc).isoformat()); checkpoint(state); start=time.perf_counter()
        try:
            path=fit_item(item,data,hashes,fold_hash,sig)
            if not verify(path,item,sig,data): raise ValueError('Artefato não reproduziu previsões')
            item.update(status='concluido',artefato=str(path),observacao='Artefato e previsões verificados'); count+=1
        except KeyboardInterrupt:
            item.update(status='pendente',observacao='Interrompido; poderá ser retomado.'); raise
        except Exception as e:
            item.update(status='falhou',observacao=repr(e))
            atomic_append({'experiment_id':item['id'],'scenario':s,'algorithm':'RandomForestClassifier','config':json.dumps(item['config'],ensure_ascii=False),'status':'falhou','manifest_sha256':hashes['manifest_sha256'],'created_utc':datetime.now(timezone.utc).isoformat()})
            raise
        finally:
            item['tempo_efetivo_segundos']=round(time.perf_counter()-start,2); checkpoint(state)
    checkpoint(state); print('FILA',pd.Series([x['status'] for x in items]).value_counts().to_dict(),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--only',nargs='+'); p.add_argument('--max-new',type=int); p.add_argument('--audit-only',action='store_true'); a=p.parse_args(); run(a.only,a.max_new,a.audit_only)
