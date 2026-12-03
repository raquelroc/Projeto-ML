"""Comparação de candidatos e proposta acadêmica de política; teste reservado."""
import base64
import itertools
import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,roc_curve,precision_recall_curve
from sklearn.model_selection import StratifiedKFold
from src.data_loader import ROOT
from .catboost_model import fold_indices,sha256
from .catboost_queue import validate_saved as validate_catboost
from .random_forest_experiments import plan as rf_plan,signature as rf_signature,verify as validate_rf
from .data_preparation import load_scenarios
from .evaluation import evaluate
from .experiment_tracker import registry
from .catboost_thresholds import escolher_limiares

OUT=ROOT/'reports/comparacao_modelos'
FIG=ROOT/'reports/figures/comparacao_modelos'
FOLDS=ROOT/'reports/experiments/logistic_regression'
ALGORITHMS={'LogisticRegression':'Regressão logística','CatBoostClassifier':'CatBoost','RandomForestClassifier':'Random Forest'}


def select(reg):
    """Uma escolha por família/cenário via CV, mais referência histórica e ablação."""
    selected=[]
    for scenario in 'AC':
        for key in ALGORITHMS:
            rows=reg[(reg.status=='concluido')&(reg.algorithm==key)&(reg.scenario==scenario)].copy()
            rows=rows[rows.model_path.notna()&rows.cv_roc_auc_mean.notna()]
            rows=rows[~rows.experiment_id.str.contains('elastic',case=False,na=False)]
            rows=rows.sort_values('created_utc').drop_duplicates('experiment_id',keep='last')
            if rows.empty: raise ValueError(f'Sem candidatos: {scenario}, {key}')
            winner=rows.sort_values(['cv_roc_auc_mean','cv_roc_auc_std','experiment_id'],ascending=[False,True,True]).iloc[0]
            selected.append((winner,'maior ROC-AUC média nos cinco folds'))
    historical=reg[(reg.experiment_id=='A_LR07_rare_20')&(reg.status=='concluido')].iloc[-1]
    if historical.experiment_id not in {r.experiment_id for r,_ in selected}: selected.append((historical,'referência histórica selecionada com validação'))
    sensitivity=reg[(reg.experiment_id=='C_CB15_sem_atraso')&(reg.status=='concluido')].iloc[-1]
    selected.append((sensitivity,'sensibilidade: C sem atributos de atraso'))
    return selected


def verify(row,data,hashes,plans):
    folder=Path(row.model_path).parent; fold_path=FOLDS/f'folds_{row.scenario}.csv'; fold_hash=sha256(fold_path)
    meta=json.loads((folder/'metadata.json').read_text(encoding='utf8'))
    if row.algorithm=='CatBoostClassifier':
        ok,reason=validate_catboost(folder,row.scenario,meta['signature']['config'],data,hashes,fold_hash)
        if not ok: raise ValueError(f'{row.experiment_id}: {reason}')
    elif row.algorithm=='RandomForestClassifier':
        item=plans[row.experiment_id]
        if not validate_rf(folder,item,rf_signature(item,hashes,fold_hash),data): raise ValueError('Random Forest incompatível: '+row.experiment_id)
    else:
        if meta.get('hashes')!=hashes: raise ValueError('Dados incompatíveis: '+row.experiment_id)
        if meta.get('warnings_convergencia'): raise ValueError('Modelo com ressalva de convergência: '+row.experiment_id)
        model=joblib.load(row.model_path); valid=data[row.scenario]['validacao']; p=model.predict_proba(valid['X'])[:,1]
        saved=pd.read_csv(folder/'validacao_probabilidades.csv')
        joined=pd.DataFrame({'id_cliente':valid['ids'],'p':p}).merge(saved,on='id_cliente',validate='one_to_one')
        if not np.allclose(joined.p,joined.probabilidade,atol=1e-9): raise ValueError('Previsão não reproduzida: '+row.experiment_id)
    cv=pd.read_csv(folder/'cv_results.csv')
    if len(cv)!=5 or set(cv.fold)!={1,2,3,4,5}: raise ValueError('Cinco folds não registrados: '+row.experiment_id)
    train=data[row.scenario]['treino']; expected=fold_indices(train['ids'],row.scenario,fold_path)
    reconstructed=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=42).split(train['X'],train['y']))
    if not all(np.array_equal(a[1],b[1]) for a,b in zip(expected,reconstructed)): raise ValueError('Folds divergentes: '+row.scenario)
    train_saved=pd.read_csv(folder/'treino_probabilidades_oof.csv'); valid_saved=pd.read_csv(folder/'validacao_probabilidades.csv')
    for kind,saved,part in [('treino',train_saved,train),('validação',valid_saved,data[row.scenario]['validacao'])]:
        if saved.id_cliente.duplicated().any() or set(saved.id_cliente)!=set(part['ids']): raise ValueError('IDs diferentes em '+kind)
        real=pd.DataFrame({'id_cliente':part['ids'],'alvo_esperado':part['y']}); merged=saved.merge(real,on='id_cliente',validate='one_to_one')
        if not (merged.alvo==merged.alvo_esperado).all(): raise ValueError('Alvo inconsistente em '+kind)
    return train_saved,valid_saved


def metrics_rows(chosen,data,hashes):
    plans={x['id']:x for x in rf_plan()}; output=[]; predictions={}
    for r,role in chosen:
        train,val=verify(r,data,hashes,plans); folder=Path(r.model_path).parent
        m=json.loads((folder/'metrics.json').read_text(encoding='utf8'))
        output.append({'cenario':r.scenario,'algoritmo':ALGORITHMS[r.algorithm],'modelo':r.experiment_id,'papel':role,'cv_roc_auc':r.cv_roc_auc_mean,'cv_desvio':r.cv_roc_auc_std,'cv_ap':r.cv_average_precision_mean,'oof_brier':m['oof_treino']['brier_score'],'oof_log_loss':m['oof_treino']['log_loss'],'validacao_roc_auc':r.validation_roc_auc,'validacao_ap':r.validation_average_precision,'acuracia_05':r.validation_accuracy,'precisao_05':r.validation_precision,'recall_05':r.validation_recall,'f1_05':r.validation_f1,'brier_validacao':r.validation_brier_score,'log_loss_validacao':r.validation_log_loss,'caminho_modelo':Path(r.model_path).relative_to(ROOT).as_posix()})
        predictions[r.experiment_id]={'treino':train,'validacao':val}
    return pd.DataFrame(output),predictions


def paired(comparison,predictions):
    out=[]; rng=np.random.RandomState(42)
    for s in 'AC':
        subset=comparison[(comparison.cenario==s)&comparison.papel.eq('maior ROC-AUC média nos cinco folds')]
        for a,b in itertools.combinations(subset.modelo,2):
            x=predictions[a]['validacao'].sort_values('id_cliente').reset_index(drop=True); y=predictions[b]['validacao'].sort_values('id_cliente').reset_index(drop=True)
            if not x[['id_cliente','alvo']].equals(y[['id_cliente','alvo']]): raise ValueError('Clientes ou classes não pareados')
            labels=x.alvo.to_numpy(); p=x.probabilidade.to_numpy();q=y.probabilidade.to_numpy();ix=[np.flatnonzero(labels==v) for v in (0,1)]
            diff=roc_auc_score(labels,p)-roc_auc_score(labels,q); samples=[]
            for _ in range(1000):
                bidx=np.concatenate([rng.choice(c,len(c),replace=True) for c in ix]);samples.append(roc_auc_score(labels[bidx],p[bidx])-roc_auc_score(labels[bidx],q[bidx]))
            low,high=np.percentile(samples,[2.5,97.5]);out.append({'cenario':s,'modelo_a':a,'modelo_b':b,'delta_auc_a_menos_b':diff,'ic95_inferior':low,'ic95_superior':high,'n_clientes':len(labels),'reamostragens':1000})
    return pd.DataFrame(out)


def calibrated_candidates(reg,comparison,data,hashes):
    """Versões calibradas já existentes; não escolhe pela validação."""
    result=[]
    for _,base in comparison[~comparison.papel.str.startswith('sensibilidade')].iterrows():
        possibles=reg[(reg.status=='concluido')&reg.algorithm.isin(['CalibratedClassifierCV','RandomForestCalibrated'])&reg.experiment_id.str.startswith(base.modelo+'_calibr',na=False)]
        possibles=possibles.sort_values('created_utc').drop_duplicates('experiment_id',keep='last')
        for _,r in possibles.iterrows():
            folder=Path(r.model_path).parent;meta=json.loads((folder/'metadata.json').read_text(encoding='utf8'))
            if meta.get('hashes')!=hashes: raise ValueError('Calibrador com hashes diferentes: '+r.experiment_id)
            if meta.get('modelo_origem',base.modelo)!=base.modelo: raise ValueError('Origem da calibração incompatível')
            if 'origem' in meta and Path(meta['origem'])!=ROOT/Path(base.caminho_modelo): raise ValueError('Versão de origem da calibração incompatível')
            data_val=data[base.cenario]['validacao']; saved=pd.read_csv(folder/'validacao_probabilidades.csv');model=joblib.load(r.model_path)
            expected=pd.DataFrame({'id_cliente':data_val['ids'],'p':model.predict_proba(data_val['X'])[:,1]});merged=saved.merge(expected,on='id_cliente',validate='one_to_one')
            if len(merged)!=len(expected) or not np.allclose(merged.probabilidade,merged.p,atol=1e-9): raise ValueError('Calibrador não reproduziu probabilidades: '+r.experiment_id)
            result.append({'cenario':base.cenario,'algoritmo':base.algoritmo,'modelo_origem':base.modelo,'calibrador':meta['metodo'],'modelo_calibrado':r.experiment_id,'roc_auc_validacao':r.validation_roc_auc,'ap_validacao':r.validation_average_precision,'brier_validacao':r.validation_brier_score,'log_loss_validacao':r.validation_log_loss,'brier_original':base.brier_validacao,'log_loss_original':base.log_loss_validacao})
    return pd.DataFrame(result,columns=['cenario','algoritmo','modelo_origem','calibrador','modelo_calibrado','roc_auc_validacao','ap_validacao','brier_validacao','log_loss_validacao','brier_original','log_loss_original'])


def policy(comparison,predictions):
    """Metas OOF ilustrativas; retidas antes da simulação na validação."""
    policies={}; buckets=[]
    for scenario in 'AC':
        rows=comparison[(comparison.cenario==scenario)&comparison.papel.eq('maior ROC-AUC média nos cinco folds')]
        winner=rows.sort_values('cv_roc_auc',ascending=False).iloc[0]
        tr=predictions[winner.modelo]['treino']; val=predictions[winner.modelo]['validacao']
        grid=pd.DataFrame([evaluate(tr.alvo,tr.probabilidade_oof,round(float(t),2)) for t in np.linspace(.05,.95,91)])
        chosen=escolher_limiares(grid); lower=chosen['recall_0.8']; upper=chosen['precision_0.6']
        if lower is None or upper is None or not lower<upper: raise ValueError('Metas OOF inviáveis ou faixas inconsistentes em '+scenario)
        labels=['Faixa 1: fluxo padrão','Faixa 2: revisão','Faixa 3: revisão prioritária'];p=val.probabilidade
        band=np.where(p<lower,0,np.where(p<upper,1,2))
        for k,name in enumerate(labels):
            part=val[band==k]; count=len(part);positive=int(part.alvo.sum())
            buckets.append({'cenario':scenario,'modelo':winner.modelo,'faixa':name,'n':count,'inadimplentes':positive,'nao_inadimplentes':count-positive,'taxa_observada':positive/count if count else None})
        policies[scenario]={'modelo':winner.modelo,'limiar_recall80':lower,'limiar_precisao60':upper,'metrica_validacao_limite_inferior':evaluate(val.alvo,val.probabilidade,lower),'metrica_validacao_limite_superior':evaluate(val.alvo,val.probabilidade,upper),'alerta':'Limiar OOF não aninhado à seleção do modelo; metas de treino podem não se manter. Pontuações não são necessariamente probabilidades calibradas.'}
    return policies,pd.DataFrame(buckets)


def plot(comparison,predictions,bands):
    FIG.mkdir(parents=True,exist_ok=True); paths={}
    for s in 'AC':
        sub=comparison[comparison.cenario==s]; y=np.arange(len(sub)); fig,axes=plt.subplots(1,2,figsize=(13,max(4,len(sub)*.8)))
        axes[0].barh(y-.17,sub.cv_roc_auc,.33,label='ROC-AUC CV');axes[0].errorbar(sub.cv_roc_auc,y-.17,xerr=sub.cv_desvio,fmt='none',ecolor='black',capsize=3);axes[0].barh(y+.17,sub.validacao_roc_auc,.33,label='ROC-AUC validação');axes[0].set_yticks(y,sub.modelo);axes[0].invert_yaxis();axes[0].set(xlim=(0,1),xlabel='ROC-AUC',title='Ordenação de risco');axes[0].legend(fontsize=8)
        axes[1].barh(y-.17,sub.validacao_ap,.33,label='Average Precision');axes[1].barh(y+.17,sub.brier_validacao,.33,label='Brier (menor é melhor)');axes[1].set_yticks(y,sub.modelo);axes[1].invert_yaxis();axes[1].set(xlim=(0,1),title='Validação: métricas distintas');axes[1].legend(fontsize=8);fig.suptitle(f'Cenário {s}: modelos na mesma população');fig.tight_layout();p=FIG/f'comparacao_{s}.png';fig.savefig(p,dpi=145,bbox_inches='tight');plt.close(fig);paths['comparacao_'+s]=p
        fig,axes=plt.subplots(1,2,figsize=(11,4.3))
        for _,r in sub[sub.papel.eq('maior ROC-AUC média nos cinco folds')].iterrows():
            d=predictions[r.modelo]['validacao'];fpr,tpr,_=roc_curve(d.alvo,d.probabilidade);pr,rec,_=precision_recall_curve(d.alvo,d.probabilidade);axes[0].plot(fpr,tpr,label=r.modelo);axes[1].plot(rec,pr,label=r.modelo)
        axes[0].plot([0,1],[0,1],':',color='gray');axes[0].set(xlabel='Taxa de falsos positivos',ylabel='Recall',title='Curva ROC');axes[1].set(xlabel='Recall',ylabel='Precisão',title='Curva precisão–recall');[ax.legend(fontsize=7) for ax in axes];fig.suptitle('Validação — cenário '+s);fig.tight_layout();p=FIG/f'curvas_{s}.png';fig.savefig(p,dpi=145,bbox_inches='tight');plt.close(fig);paths['curvas_'+s]=p
        part=bands[bands.cenario==s]; fig,ax=plt.subplots(figsize=(8,4));pos=np.arange(len(part));ax.bar(pos,part.nao_inadimplentes,label='Não inadimplentes',color='#4c78a8');ax.bar(pos,part.inadimplentes,bottom=part.nao_inadimplentes,label='Inadimplentes',color='#e45756');ax.set_xticks(pos,['Padrão','Revisão','Prioritária']);ax.set(ylabel='Clientes na validação',title='Simulação das faixas — cenário '+s);ax.legend();fig.tight_layout();p=FIG/f'politica_{s}.png';fig.savefig(p,dpi=145,bbox_inches='tight');plt.close(fig);paths['politica_'+s]=p
    return paths


def build_notebook(comparison,pairs,calibrated,policies,bands,paths,hashes):
    cells=[]
    def md(t): cells.append({'cell_type':'markdown','metadata':{},'source':t.strip().splitlines(keepends=True)})
    def code(src,out=None): cells.append({'cell_type':'code','metadata':{},'source':src.strip().splitlines(keepends=True),'execution_count':None,'outputs':[] if out is None else [{'output_type':'stream','name':'stdout','text':out+'\n'}]})
    def img(key):
        p=paths[key];rel=p.relative_to(ROOT).as_posix();cells.append({'cell_type':'code','metadata':{},'source':f'from IPython.display import display, Image\ndisplay(Image(filename=str(root / "{rel}")))'.splitlines(keepends=True),'execution_count':None,'outputs':[{'output_type':'display_data','metadata':{},'data':{'image/png':base64.b64encode(p.read_bytes()).decode('ascii'),'text/plain':'<Gráfico agregado>'}}]})
    md('''# 08 — Comparação dos melhores modelos e proposta de política de crédito

Este notebook responde a duas perguntas: **como priorizar o risco de novos clientes** com dados cadastrais (cenário A) e **como acompanhar clientes com histórico observado** (cenário C). Compara candidatos de regressão logística, CatBoost e Random Forest sem misturar as populações. O cenário B é controle para avaliar a contribuição do histórico, não um terceiro produto.

Os resultados são preliminares: o CatBoost e algumas rodadas da floresta permanecem incompletos, e a validação já foi consultada nos estudos. As informações não permitem confirmar disponibilidade temporal dos dados de C, que é retrospectivo. O conjunto de teste continua reservado e não foi usado neste notebook.''')
    md('''## 1. Como os candidatos foram escolhidos

Para cada algoritmo em A e C, a regra principal é **maior ROC-AUC média nos cinco folds originais de treinamento**; em empate, menor desvio e depois identificador. A seleção usa os modelos concluídos e auditados, não os que ainda aguardam execução. O modelo `A_LR07_rare_20` aparece como referência adicional porque foi anteriormente escolhido por uma regra histórica que utilizou também a validação; ele não substitui a escolha por CV. `C_CB15_sem_atraso` é uma análise de sensibilidade, não o melhor CatBoost por CV.

CV média e desvio vêm dos mesmos folds por cenário; para a regressão logística, o manifesto e a reconstrução determinística da divisão foram conferidos, mas o artefato histórico não guardava hash individual dos folds. Dados, rótulos, IDs e probabilidades de validação foram conferidos nos arquivos locais; nenhuma informação individual é apresentada. A seleção entre muitas configurações e algumas buscas não aninhadas pode gerar otimismo nas métricas internas.''')
    code('''from pathlib import Path
import pandas as pd
root = Path.cwd()
if not (root / 'reports').exists(): root = root.parent
resultados = pd.read_csv(root / 'reports/comparacao_modelos/candidatos.csv')
colunas = ['cenario','algoritmo','modelo','papel','cv_roc_auc','cv_desvio','cv_ap','oof_brier','validacao_roc_auc','validacao_ap','acuracia_05','precisao_05','recall_05','f1_05','brier_validacao']
print(resultados[colunas].round(4).to_string(index=False))''',comparison[['cenario','algoritmo','modelo','papel','cv_roc_auc','cv_desvio','cv_ap','oof_brier','validacao_roc_auc','validacao_ap','acuracia_05','precisao_05','recall_05','f1_05','brier_validacao']].round(4).to_string(index=False))
    md('''## 2. Métricas para tomar a decisão

ROC-AUC mede a ordenação do risco; Average Precision resume precisão e recall em vários limiares. Brier e log loss medem qualidade probabilística: menores são melhores, mas pesos de classe e reamostragem podem deslocar as probabilidades. Acurácia, precisão, recall e F1 abaixo usam limiar 0,5. **Uma boa ROC-AUC não garante bom recall em 0,5**, e uma pontuação sem calibração adequada não deve ser lida como probabilidade real de inadimplência.

Os intervalos nos gráficos de CV são desvios entre cinco folds, não intervalos de confiança. Os intervalos bootstrap pareados comparam ROC-AUC na mesma validação, condicionados aos candidatos já selecionados: não corrigem a seleção múltipla e não substituem uma avaliação final independente.''')
    for s,title in [('A','Novos clientes — aplicação'),('C','Clientes com histórico — comportamento')]:
        sub=comparison[comparison.cenario==s]; main=sub[sub.papel.eq('maior ROC-AUC média nos cinco folds')];winner=main.sort_values('cv_roc_auc',ascending=False).iloc[0]
        md(f'''## 3. Cenário {s} — {title}

As três famílias são avaliadas nos mesmos clientes deste cenário. O candidato com maior média CV entre os três é **{winner.modelo}** ({winner.cv_roc_auc:.4f} ± {winner.cv_desvio:.4f}); na validação, ROC-AUC foi {winner.validacao_roc_auc:.4f}, AP {winner.validacao_ap:.4f} e Brier {winner.brier_validacao:.4f}. Isso o torna uma **referência provisória para aprofundamento**, não vencedor final.

Compare também estabilidade, AP, Brier, log loss e os erros de decisão. {'As features são cadastrais; confirme que estavam disponíveis no cadastro.' if s=='A' else 'O histórico é retrospectivo e pode conter informação posterior ao momento do score; não habilite seu uso prospectivo sem reconstruir uma janela temporal válida.'}''')
        img('comparacao_'+s);md('As curvas abaixo usam apenas a validação. Na curva de precisão–recall, uma mudança de limiar altera a proporção de alertas corretos e de inadimplentes identificados.');img('curvas_'+s)
        ps=pairs[pairs.cenario==s]
        code(f"pareadas = pd.read_csv(root / 'reports/comparacao_modelos/comparacoes_pareadas.csv')\nprint(pareadas[pareadas.cenario == '{s}'].round(4).to_string(index=False))",ps.round(4).to_string(index=False))
        excluded=int(((ps.ic95_inferior>0)|(ps.ic95_superior<0)).sum())
        md(f'**Como ler as diferenças pareadas:** {excluded} de {len(ps)} intervalos bootstrap desta tabela não incluem zero; os demais incluem. São comparações exploratórias em uma validação consultada várias vezes, sem correção para seleção ou múltiplas comparações. Um intervalo que inclui zero não prova igualdade entre algoritmos.')
        if s=='C':
            base=sub[sub.modelo.eq('C_CB15_sem_atraso')].iloc[0]
            md(f"### Referência sem atrasos\n\n`C_CB15_sem_atraso` obteve ROC-AUC {base.validacao_roc_auc:.4f} na mesma validação. A retirada desse grupo ajuda a investigar a dependência de informações de pagamento, mas outras variáveis também podem ter vazamento temporal. Não conclua causalidade.")
    md('''## 4. Calibração das versões disponíveis

As versões sigmoid e isotônica já existentes dos candidatos aparecem abaixo com Brier e log loss de validação, junto aos valores do modelo original. A calibração foi ajustada com dados internos de treinamento; uma melhora nesta validação não garante melhora futura e não deve ser usada isoladamente para selecionar o vencedor. Não há calibradores concluídos para todos os candidatos. Os cortes da política a seguir pertencem aos modelos **originais** e não podem ser transferidos automaticamente para uma versão calibrada.''')
    code("calibracao = pd.read_csv(root / 'reports/comparacao_modelos/calibracao_disponivel.csv')\nprint(calibracao.round(4).to_string(index=False))",calibrated.round(4).to_string(index=False))
    lr=calibrated[(calibrated.modelo_origem=='C_LR13_tuned')&calibrated.calibrador.isin(['sigmoid','isotonic'])]
    if set(lr.calibrador)=={'sigmoid','isotonic'}:
        si=lr[lr.calibrador=='sigmoid'].iloc[0];iso=lr[lr.calibrador=='isotonic'].iloc[0]
        md(f'**Exemplo de trade-off em C:** no candidato logístico, a calibração isotônica teve Brier {iso.brier_validacao:.4f} e log loss {iso.log_loss_validacao:.4f}; a sigmoid teve Brier {si.brier_validacao:.4f} e log loss {si.log_loss_validacao:.4f}. Uma métrica isolada não basta para decidir, especialmente com 111 clientes de validação. Os cortes aplicados abaixo usam o modelo original.')
    md('''## 5. Proposta acadêmica de política de decisão

**Objetivo:** organizar a revisão de crédito sem transformar um escore incerto em decisão automática. Como a atividade não forneceu custos dos erros, capacidade de análise, margens, regras de crédito nem dados temporais completos, esta é uma **política proposta para simulação e validação com a Praso**, não uma regra operacional aprovada.

Os dois cortes foram escolhidos separadamente para cada modelo nas previsões OOF do treinamento: o corte inferior é o maior valor da grade que atinge recall de pelo menos 80%; o superior maximiza o recall entre valores com precisão de pelo menos 60%, desempate pelo maior corte. As metas e a escolha dos modelos não são totalmente aninhadas, podem ser otimistas e não precisam se repetir na validação. Os números são **limiares de escore específicos de cada modelo**, não faixas universais de probabilidade nem custos monetários.

| Faixa proposta | Ação simulada |
|---|---|
| Escore abaixo do corte inferior | Seguir o fluxo cadastral e de crédito padrão, sujeito às demais verificações. |
| Entre os cortes | Encaminhar para revisão manual dos dados, histórico disponível e documentação. |
| A partir do corte superior | Priorizar revisão especializada; avaliar informação adicional e alternativas de limite ou garantia conforme regras da empresa. Não recusar automaticamente pelo escore. |

Para cliente já cadastrado sem histórico suficiente ou sem comprovação de que os dados comportamentais precedem o score, usar provisoriamente a análise de aplicação A. Dados ausentes devem ser sinalizados, e decisões devem poder ser revisadas e justificadas.''')
    for s in 'AC':
        p=policies[s];part=bands[bands.cenario==s]; lower=p['metrica_validacao_limite_inferior'];upper=p['metrica_validacao_limite_superior']
        md(f'''### Política simulada — cenário {s}

Modelo de referência: **{p['modelo']}**. Corte inferior {p['limiar_recall80']:.2f}; corte superior {p['limiar_precisao60']:.2f}. No corte inferior, a validação apresentou recall {lower['recall']:.4f}, precisão {lower['precision']:.4f}, {lower['fn']} falsos negativos e {lower['fp']} falsos positivos. No corte superior, a precisão foi {upper['precision']:.4f} e o recall {upper['recall']:.4f}. Esses resultados não garantem que as metas OOF se mantenham em clientes futuros.''')
        code(f"faixas = pd.read_csv(root / 'reports/comparacao_modelos/politica_faixas_validacao.csv')\nprint(faixas[faixas.cenario == '{s}'].round(4).to_string(index=False))",part.round(4).to_string(index=False));img('politica_'+s)
    md('''## 6. Recomendações e próximos passos

1. **Novos clientes:** aprofundar o candidato de A com maior ROC-AUC CV, comparando-o à referência logística histórica quanto a calibração, estabilidade, custo de inferência e facilidade de explicação.
2. **Clientes com histórico:** manter o candidato de C como pesquisa retrospectiva; testar também a versão sem atrasos, reconstruir atributos com datas anteriores ao score e obter validação temporal antes de uso prospectivo.
3. **Política:** acordar com a Praso custos de falsos positivos e negativos, capacidade de revisão, limites de crédito e consequências; medir desempenho por grupos e monitorar estabilidade, calibração e mudanças na população.
4. **Consolidação:** finalizar experimentos pendentes, congelar candidatos e política com dados de treino e validação, definir o contrato de inferência a partir dos dados brutos e somente então autorizar a avaliação final no teste reservado.

Os pipelines atuais exigem features determinísticas e listas auxiliares do projeto. Este notebook não constitui integração pronta para produção.''')
    md(f"**Reprodutibilidade:** manifesto SHA-256 `{hashes['manifest_sha256']}`; arquivos locais agregados em `reports/comparacao_modelos/`. Para atualizar sem treinar novos modelos ou acessar teste: `python -m src.modeling.comparacao_tres_algoritmos`. A regeneração não sobrescreve um notebook existente sem a opção explícita `--refresh`.")
    return {'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},'nbformat':4,'nbformat_minor':4}


def main(refresh=False):
    notebook=ROOT/'notebooks/08_comparacao_modelos.ipynb'
    if (OUT/'final'/'avaliacao.json').exists(): raise RuntimeError('Entrega final já avaliada: preservar congelamento e atualizar documentos com python -m src.modeling.entrega_final.')
    if notebook.exists() and not refresh: raise FileExistsError('Notebook já existe; preserve edições e use --refresh explicitamente para regenerar.')
    OUT.mkdir(parents=True,exist_ok=True);data,hashes=load_scenarios();chosen=select(registry());comparison,predictions=metrics_rows(chosen,data,hashes)
    pairs=paired(comparison,predictions);calibrated=calibrated_candidates(registry(),comparison,data,hashes);policies,bands=policy(comparison,predictions);paths=plot(comparison,predictions,bands)
    comparison.to_csv(OUT/'candidatos.csv',index=False,encoding='utf8');pairs.to_csv(OUT/'comparacoes_pareadas.csv',index=False,encoding='utf8');calibrated.to_csv(OUT/'calibracao_disponivel.csv',index=False,encoding='utf8');bands.to_csv(OUT/'politica_faixas_validacao.csv',index=False,encoding='utf8');(OUT/'politica_limiares.json').write_text(json.dumps(policies,ensure_ascii=False,indent=2),encoding='utf8')
    notebook.write_text(json.dumps(build_notebook(comparison,pairs,calibrated,policies,bands,paths,hashes),ensure_ascii=False,indent=1)+'\n',encoding='utf8')
    print('Comparação e política propostas:',notebook)
    print('Recomendações por CV:',{s:policies[s]['modelo'] for s in 'AC'})


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--refresh',action='store_true');main(p.parse_args().refresh)
