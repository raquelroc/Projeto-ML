"""Registra resultados novos no notebook, sem substituir células existentes."""
import json
import base64
from datetime import datetime, timezone
from pathlib import Path
from src.data_loader import ROOT
from .experiment_tracker import registry

INITIAL={'A_CB01_baseline_native','A_CB02_onehot','B_CB01_baseline_native','C_CB01_baseline_native','C_CB09_depth_4','C_CB15_sem_atraso'}


def question(name):
    if 'CB05_balanced' in name: return 'O peso automático Balanced melhora o equilíbrio entre discriminação e identificação de inadimplentes?'
    if 'CB05_sqrt' in name: return 'Um peso automático SqrtBalanced produz um compromisso melhor que o baseline sem pesos?'
    if 'CB03_rare' in name: return 'O agrupamento de categorias raras melhora a generalização em relação às categorias nativas sem agrupamento?'
    if 'CB06_weight' in name: return 'O peso positivo especificado altera discriminação, recall e calibração frente ao baseline?'
    if 'CB07_over' in name or 'CB08_under' in name: return 'Reamostrar somente o treino ajuda em relação à distribuição original?'
    return 'Esta alteração controlada melhora o resultado frente ao baseline nativo do mesmo cenário?'


def add_experiment(notebook, row, baseline):
    path=str(row.model_path)
    if any(c.get('metadata',{}).get('praso_catboost_artifact')==path for c in notebook['cells']): return False
    info=json.loads((Path(path).parent/'metadata.json').read_text(encoding='utf-8'))
    cfg=info['signature']['config']
    def f(v): return f'{float(v):.4f}'
    delta=float(row.validation_roc_auc)-float(baseline.validation_roc_auc)
    text=f'''### Continuação — {row.experiment_id}

**Pergunta e hipótese:** {question(row.experiment_id)} A hipótese é investigada, não assumida como verdadeira.

**Referência:** baseline nativo do cenário {row.scenario}; mesmos cinco folds, partições e teste reservado. **Alteração:** `{json.dumps(cfg,ensure_ascii=False,sort_keys=True)}`. As contagens antes e após o ajuste final foram {info['contagens_antes']} e {info['contagens_apos']}, respectivamente.

**Resultado:** ROC-AUC CV {f(row.cv_roc_auc_mean)} ± {f(row.cv_roc_auc_std)}; validação: ROC-AUC {f(row.validation_roc_auc)}, AP {f(row.validation_average_precision)}, acurácia {f(row.validation_accuracy)}, precisão {f(row.validation_precision)}, recall {f(row.validation_recall)}, F1 {f(row.validation_f1)}, Brier {f(row.validation_brier_score)} e log loss {f(row.validation_log_loss)}. As métricas de classificação usam limiar 0,5. A diferença de ROC-AUC de validação frente ao baseline é {delta:+.4f}.

**Interpretação e limitação:** compare também CV, calibração e falsos positivos/negativos; uma diferença pontual não comprova superioridade. {('O cenário C é retrospectivo e pode conter vazamento temporal.' if row.scenario=='C' else 'A disponibilidade temporal das informações cadastrais deve ser confirmada.')} O modelo está salvo em `{path}`; o teste não foi utilizado.'''
    cell={'cell_type':'markdown','metadata':{'praso_catboost_artifact':path},'source':text.splitlines(keepends=True)}
    position=next((i for i,c in enumerate(notebook['cells']) if c['cell_type']=='markdown' and ''.join(c.get('source',[])).startswith('## Reproduzir')),len(notebook['cells']))
    notebook['cells'].insert(position,cell); return True


def sync():
    path=ROOT/'notebooks/06_catboost.ipynb'; nb=json.loads(path.read_text(encoding='utf-8'))
    reg=registry(); reg=reg[(reg.algorithm=='CatBoostClassifier')&(reg.status=='concluido')]
    count=0
    for _,row in reg.iterrows():
        if row.experiment_id in INITIAL: continue
        base=reg[reg.experiment_id==f'{row.scenario}_CB01_baseline_native']
        if base.empty: continue
        count+=int(add_experiment(nb,row,base.iloc[-1]))
    marker='praso_continuacao_thresholds_v1'
    if not any(c.get('metadata',{}).get(marker) for c in nb['cells']):
        blocks=[]
        def md(content): blocks.append({'cell_type':'markdown','metadata':{marker:True},'source':content.splitlines(keepends=True)})
        def figure(file):
            if file.exists():
                blocks.append({'cell_type':'code','metadata':{marker:True},'source':[f'from IPython.display import display, Image\ndisplay(Image(filename=str(root / "{file.relative_to(ROOT).as_posix()}")))'], 'execution_count':None,'outputs':[{'output_type':'display_data','metadata':{},'data':{'image/png':base64.b64encode(file.read_bytes()).decode('ascii'),'text/plain':'<Gráfico agregado>'}}]})
        md('## Continuação: limiares e comparação pareada\n\nEsta seção atualiza as pendências anteriores: limiares dos três baselines foram estudados, enquanto calibração e a busca ampla permanecem pendentes. A escolha dos limiares foi feita nas previsões fora do fold do treino e sua aplicação foi avaliada na validação, sem usar o teste. Não há custos de negócio informados para definir uma política operacional. Para retomar sem retreinar modelos válidos, use `python -m src.modeling.catboost_queue`; para apenas verificar os artefatos, use `python -m src.modeling.catboost_queue --audit-only`. Consulte o README para limitar a quantidade de experimentos.\n')
        for scenario in 'ABC':
            files=sorted((ROOT/'reports/experiments/catboost/thresholds'/scenario/f'{scenario}_CB01_baseline_native').glob('run_*/thresholds.json'))
            if not files: continue
            result=json.loads(files[-1].read_text(encoding='utf-8'))
            lines=[f'### Cenário {scenario}: como o limiar muda a decisão\n']
            for criterion in ('f1','f2'):
                t=result['thresholds_treino_oof'][criterion]; v=result['validacao'][criterion]
                lines.append(f"Máximo {criterion.upper()} no treino: limiar {t:.2f}; validação com precisão {v['precision']:.4f}, recall {v['recall']:.4f}, F1 {v['f1']:.4f} e acurácia {v['accuracy']:.4f}.\n")
            lines.append('O gráfico mostra as métricas no treino OOF em diferentes limiares; a escolha não demonstra que o mesmo resultado se repetirá em novos clientes.\n')
            md('\n'.join(lines)); figure(files[-1].parent/'thresholds.png')
        pairs=sorted((ROOT/'reports/experiments/catboost/comparacoes').glob('run_*/comparacao.json'))
        if pairs:
            data=json.loads(pairs[-1].read_text(encoding='utf-8')); delta=data.get('C_sem_atraso_menos_B')
            if delta:
                md(f"### C sem atrasos comparado a B\n\nNa mesma validação, a diferença de ROC-AUC foi {delta['diferenca_auc']:.4f}, com IC bootstrap de 95% [{delta['ic95_percentil'][0]:.4f}, {delta['ic95_percentil'][1]:.4f}]. O intervalo inclui zero; não há evidência conclusiva de vantagem nesta amostra. A remoção de atrasos não elimina automaticamente vazamento temporal de outras variáveis.\n")
        if len(blocks)>1:
            pos=next((i for i,c in enumerate(nb['cells']) if c['cell_type']=='markdown' and ''.join(c.get('source',[])).startswith('## Reproduzir')),len(nb['cells']))
            nb['cells'][pos:pos]=blocks; count+=len(blocks)
    marker_comparison='praso_pesos_metas_v1'
    if not any(c.get('metadata',{}).get(marker_comparison) for c in nb['cells']):
        lines=['## Pesos balanceados em condições comparáveis\n\nAs metas são impostas no treino OOF e os limiares congelados antes da validação. Por variação amostral, a meta não precisa ser atingida na validação.\n']
        for scenario in ('A','C'):
            for suffix in ('CB01_baseline_native','CB05_balanced'):
                model_id=f'{scenario}_{suffix}'
                files=sorted((ROOT/'reports/experiments/catboost/thresholds'/scenario/model_id).glob('run_*/thresholds.json'))
                if not files: continue
                result=json.loads(files[-1].read_text(encoding='utf-8'))
                for criterion, label in [('recall_0.7','recall 70%'),('precision_0.5','precisão 50%')]:
                    t=result['thresholds_treino_oof'][criterion]
                    if t is None: lines.append(f'- {model_id}, meta {label}: não atingida no treino OOF.\n'); continue
                    v=result['validacao'][criterion]
                    lines.append(f"- {model_id}, meta {label}: limiar {t:.2f}; precisão na validação {v['precision']:.4f}, recall {v['recall']:.4f}, F1 {v['f1']:.4f}.\n")
        if len(lines)==9:
            cell={'cell_type':'markdown','metadata':{marker_comparison:True},'source':lines}
            pos=next((i for i,c in enumerate(nb['cells']) if c['cell_type']=='markdown' and ''.join(c.get('source',[])).startswith('## Reproduzir')),len(nb['cells']))
            nb['cells'].insert(pos,cell); count+=1
    chart_marker='praso_continuacao_graficos_v1'
    if not any(c.get('metadata',{}).get(chart_marker) for c in nb['cells']):
        paths=[ROOT/'reports/figures/catboost/explicativos'/f'metricas_{s}.png' for s in 'ABC']
        if all(p.exists() for p in paths):
            blocks=[{'cell_type':'markdown','metadata':{chart_marker:True},'source':['## Comparação visual dos modelos concluídos\n\nAs barras comparam métricas na validação do mesmo cenário; os pontos mostram média e desvio da ROC-AUC nos cinco folds de treino. O gráfico mostra os modelos iniciais e até quatro novos por cenário, enquanto o quadro padronizado lista todos os concluídos. Recall usa limiar 0,5. Para atualizar as imagens, execute `python -m src.modeling.catboost_report` e reexecute as células.\n']}]
            for file in paths:
                source=f'from IPython.display import display, Image\ndisplay(Image(filename=str(root / "{file.relative_to(ROOT).as_posix()}")))'
                blocks.append({'cell_type':'code','metadata':{chart_marker:True},'source':source.splitlines(keepends=True),'execution_count':None,'outputs':[{'output_type':'display_data','metadata':{},'data':{'image/png':base64.b64encode(file.read_bytes()).decode('ascii'),'text/plain':'<Comparação agregada>'}}]})
            pos=next((i for i,c in enumerate(nb['cells']) if c['cell_type']=='markdown' and ''.join(c.get('source',[])).startswith('## Reproduzir')),len(nb['cells']))
            nb['cells'][pos:pos]=blocks; count+=len(blocks)
    queue_marker='praso_continuacao_fila_v1'
    if not any(c.get('metadata',{}).get(queue_marker) for c in nb['cells']):
        text=('## Retomada com checkpoint\n\nPara verificar os modelos existentes sem treinar, execute `python -m src.modeling.catboost_queue --audit-only`. Para continuar duas configurações novas, use `python -m src.modeling.catboost_queue --max-new 2`. A fila verifica artefatos e registra checkpoints; use uma instância por vez. O plano integral e as buscas adicionais podem levar muitas horas. Consulte o README e o relatório para as etapas pendentes.\n')
        cell={'cell_type':'markdown','metadata':{queue_marker:True},'source':text.splitlines(keepends=True)}
        pos=next((i for i,c in enumerate(nb['cells']) if c['cell_type']=='markdown' and ''.join(c.get('source',[])).startswith('## Reproduzir')),len(nb['cells']))
        nb['cells'].insert(pos,cell); count+=1
    if count: path.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    print('Resultados novos acrescentados ao notebook:',count)


if __name__=='__main__': sync()
