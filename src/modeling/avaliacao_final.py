"""Entrega final: congelamento anterior e avaliação única do conjunto reservado.

As escolhas e limiares são gravados antes do primeiro acesso à partição de teste.
Não ajusta estimadores e não altera candidatos com base no resultado do teste.
"""
import argparse
import hashlib
import json
import platform
from datetime import datetime,timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from src.data_loader import ROOT,PROCESSED,load_raw
from src.data_validation import validate_raw
from src.preprocessing import preprocess
from src.feature_engineering import client_features,aggregate_orders
from .data_preparation import load_scenarios
from .comparacao_tres_algoritmos import select,metrics_rows
from .experiment_tracker import registry
from .evaluation import evaluate

FOLDER=ROOT/'reports/comparacao_modelos/final'
LOCK=FOLDER/'manifesto_congelado.json'


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze():
    if LOCK.exists(): raise FileExistsError('Manifesto final já existe; preserve o congelamento anterior.')
    data,hashes=load_scenarios(); selected=select(registry()); comparison,_=metrics_rows(selected,data,hashes)
    policies=json.loads((ROOT/'reports/comparacao_modelos/politica_limiares.json').read_text(encoding='utf8'))
    candidates=[]
    for _,r in comparison.iterrows():
        path=ROOT/r.caminho_modelo
        candidates.append({'cenario':r.cenario,'algoritmo':r.algoritmo,'modelo':r.modelo,'papel':r.papel,'caminho_modelo':r.caminho_modelo,'sha256_modelo':digest(path),'sha256_metricas_validacao':digest(path.parent/'validacao_probabilidades.csv'),'cv_roc_auc':r.cv_roc_auc,'cv_desvio':r.cv_desvio,'validacao_roc_auc':r.validacao_roc_auc})
    for scenario in 'AC':
        eligible=comparison[(comparison.cenario==scenario)&comparison.papel.eq('maior ROC-AUC média nos cinco folds')]
        if eligible.sort_values('cv_roc_auc',ascending=False).iloc[0].modelo!=policies[scenario]['modelo']: raise ValueError('Política não corresponde ao candidato por CV.')
    frozen={'versao':1,'criado_utc':datetime.now(timezone.utc).isoformat(),'status':'congelado_antes_teste','criterio_selecao':'Maior ROC-AUC CV por família e cenário; para proposta de cada cenário, maior ROC-AUC CV entre os três. Referências históricas e ablação são apenas comparações de sensibilidade. Sem reescolha pelo teste.','candidatos':candidates,'politica':{s:{'modelo':policies[s]['modelo'],'limiar_inferior':policies[s]['limiar_recall80'],'limiar_superior':policies[s]['limiar_precisao60']} for s in 'AC'},'hashes_dados':hashes,'hashes_folds':{s:digest(ROOT/f'reports/experiments/logistic_regression/folds_{s}.csv') for s in 'AC'},'python':platform.python_version(),'sklearn':sklearn.__version__,'observacoes':'Teste é avaliação final deste congelamento; cenário C retrospectivo e limites experimentais não constituem política aprovada.'}
    FOLDER.mkdir(parents=True,exist_ok=True)
    with LOCK.open('x',encoding='utf8') as f: json.dump(frozen,f,ensure_ascii=False,indent=2)
    print('Congelamento anterior ao teste:',LOCK,'sha256',digest(LOCK),flush=True)


def scenarios_from_raw(partitions):
    """Replica a construção determinística anterior, sem ajustar vocabulários."""
    raw_c,raw_p=load_raw();validate_raw(raw_c,raw_p);c,p=preprocess(raw_c,raw_p)
    manifest=pd.read_csv(PROCESSED/'split_manifest.csv')
    if manifest.id_cliente.duplicated().any() or set(manifest.id_cliente)!=set(c.id_cliente): raise ValueError('Manifesto incompatível')
    static=client_features(c);static['__credores']=c.serasa_credores.map(lambda x:json.dumps(x,ensure_ascii=False))
    lists=p.groupby('id_cliente').agg(__valor=('valor',lambda s:json.dumps(s.dropna().tolist(),ensure_ascii=False)),__atraso=('atraso',lambda s:json.dumps(s.dropna().tolist(),ensure_ascii=False))).reset_index()
    aggs=aggregate_orders(p,{'valor':[],'atraso':[]}).drop(columns=['proporcao_faixa_valor_desconhecida_treino','proporcao_faixa_atraso_desconhecida_treino'])
    base=static.merge(manifest,on='id_cliente',validate='one_to_one');base=base[base.particao.isin(partitions)].copy()
    matched=base[base.id_cliente.isin(lists.id_cliente)].copy();behavioral=matched.merge(aggs,on='id_cliente',validate='one_to_one').merge(lists,on='id_cliente',validate='one_to_one')
    out={}
    for s,frame in [('A',base),('B',matched),('C',behavioral)]:
        out[s]={}
        for part in partitions:
            subset=frame[frame.particao==part].copy().reset_index(drop=True)
            out[s][part]={'ids':subset.id_cliente.copy(),'y':subset.inadimplente.astype(int).copy(),'X':subset.drop(columns=['id_cliente','inadimplente','particao'])}
    return out


def evaluate_final():
    if not LOCK.exists(): raise FileNotFoundError('Congele os candidatos antes de acessar o teste.')
    result_path=FOLDER/'metricas_teste.csv'
    if result_path.exists(): raise FileExistsError('O teste já foi avaliado neste congelamento; não reavalie para selecionar modelos.')
    frozen=json.loads(LOCK.read_text(encoding='utf8'));data,hashes=load_scenarios()
    if hashes!=frozen['hashes_dados']: raise ValueError('Dados mudaram após congelamento.')
    for s in 'AC':
        if digest(ROOT/f'reports/experiments/logistic_regression/folds_{s}.csv')!=frozen['hashes_folds'][s]: raise ValueError('Folds mudaram após congelamento')
    for c in frozen['candidatos']:
        if digest(ROOT/c['caminho_modelo'])!=c['sha256_modelo']: raise ValueError('Modelo mudou após congelamento: '+c['modelo'])
    # Valida que esta reconstrução é equivalente à existente na validação ANTES da previsão no teste.
    reconstructed=scenarios_from_raw(['validacao','teste'])
    for s in 'AC':
        a=data[s]['validacao'];b=reconstructed[s]['validacao']
        if not a['ids'].equals(b['ids']) or not a['y'].equals(b['y']) or not a['X'].equals(b['X']): raise ValueError('Preparação divergente da validação anterior: '+s)
    metrics=[]; predictions={};bands=[];limit_metrics=[]
    for c in frozen['candidatos']:
        s=c['cenario'];part=reconstructed[s]['teste'];model=joblib.load(ROOT/c['caminho_modelo']);p=model.predict_proba(part['X'])[:,1]
        pred=pd.DataFrame({'id_cliente':part['ids'],'alvo':part['y'],'probabilidade':p})
        predictions[c['modelo']]=pred
        metrics.append({'cenario':s,'algoritmo':c['algoritmo'],'modelo':c['modelo'],'papel':c['papel'],'n':len(p),**evaluate(part['y'],p)})
        if c['modelo']==frozen['politica'][s]['modelo']:
            low=frozen['politica'][s]['limiar_inferior'];high=frozen['politica'][s]['limiar_superior']
            for name,t in [('inferior',low),('superior',high)]: limit_metrics.append({'cenario':s,'modelo':c['modelo'],'corte':name,**evaluate(part['y'],p,t)})
            idx=np.where(p<low,0,np.where(p<high,1,2))
            for i,label in enumerate(['Fluxo padrão','Revisão manual','Revisão prioritária']):
                sub=pred[idx==i];n=len(sub);pos=int(sub.alvo.sum());bands.append({'cenario':s,'modelo':c['modelo'],'faixa':label,'n':n,'inadimplentes':pos,'nao_inadimplentes':n-pos,'taxa_observada':pos/n if n else None})
    metrics=pd.DataFrame(metrics);limits=pd.DataFrame(limit_metrics);bands=pd.DataFrame(bands)
    # IDs e previsões individuais permanecem na área local ignorada pelo Git.
    local=FOLDER/'previsoes_locais';local.mkdir(exist_ok=True)
    for name,pred in predictions.items(): pred.to_csv(local/f'{name}.csv',index=False)
    bands.to_csv(FOLDER/'politica_faixas_teste.csv',index=False);limits.to_csv(FOLDER/'politica_cortes_teste.csv',index=False)
    info={'status':'avaliado','criado_utc':datetime.now(timezone.utc).isoformat(),'manifesto_sha256':digest(LOCK),'n_modelos':len(metrics),'recomendacoes_congeladas':{s:frozen['politica'][s]['modelo'] for s in 'AC'},'limites':'Resultados de teste não alteram a seleção. C retrospectivo; sem validade temporal demonstrada.'}
    (FOLDER/'avaliacao.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf8')
    # Marcador de conclusão é criado por último.
    metrics.to_csv(result_path,index=False)
    print('Teste avaliado uma vez com manifesto',digest(LOCK),'modelos',len(metrics),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['congelar','avaliar']);a=parser.parse_args()
    if a.action=='congelar': freeze()
    else: evaluate_final()
