"""Relatório agregado dos notebooks 04 e 05, sem treinar ou avaliar modelos."""
import base64
import io
import json
import re
import textwrap
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/'reports/relatorio_integrado_estudos_praso.pdf'
DATA = ROOT/'reports/experiments/experiment_registry.csv'
plt.rcParams.update({'font.family':'DejaVu Sans','text.parse_math':False})


def plain(text):
    text=re.sub(r'<!--.*?-->','',text,flags=re.S).replace('**','').replace('`','')
    return re.sub(r'\n{3,}','\n\n',text).strip()


def studies(name):
    nb=json.loads((ROOT/'notebooks'/name).read_text(encoding='utf-8'))
    title='Estudo'; introduction=''; change=''; results=[]
    for i,cell in enumerate(nb['cells']):
        if cell['cell_type']=='markdown':
            text=''.join(cell['source']).strip()
            if '<!-- mudancas-do-estudo -->' in text:
                change=plain(text).replace('Mudança realizada neste estudo','',1).strip()
            elif text.startswith('### ') or re.match(r'^## [3-9]\.',text):
                lines=text.split('\n'); title=lines[0].lstrip('# ').strip(); introduction=plain('\n'.join(lines[1:])); change=''
            continue
        figures=[o['data']['image/png'] for o in cell.get('outputs',[]) if 'image/png' in o.get('data',{})]
        if not figures: continue
        outputs=''.join(''.join(o.get('text',[])) for o in cell.get('outputs',[]) if o.get('output_type')=='stream')
        after=''
        for later in nb['cells'][i+1:]:
            if later['cell_type']=='code': break
            text=''.join(later.get('source',[])).strip()
            if '<!-- mudancas-do-estudo -->' in text or text.startswith('#'): break
            if text: after=plain(text); break
        for j,fig in enumerate(figures):
            label=title + (f' — gráfico {j+1}' if len(figures)>1 else '')
            results.append({'title':label,'intro':introduction,'change':change,'result':outputs,'after':after,'png':fig})
    return results


class Document:
    def __init__(self,pdf): self.pdf=pdf; self.fig=None; self.page_num=0
    def start(self,title,subtitle=''):
        self.close(); self.page_num+=1
        self.fig=plt.figure(figsize=(8.27,11.69),facecolor='white')
        self.fig.text(.08,.96,'PRASO  /  CIN0144  /  ESTUDOS DE ML',fontsize=8.5,color='#235d85',weight='bold')
        title_lines=textwrap.wrap(title,width=67,break_long_words=False)
        self.fig.text(.08,.93,'\n'.join(title_lines),fontsize=15,color='#253746',weight='bold',va='top',linespacing=1.1)
        self.fig.text(.08,.035,f'Estudo acadêmico • validação e análises exploratórias • página {self.page_num}',fontsize=7.5,color='#62727c')
        self.title=title; self.y=.925-len(title_lines)*.026
        if subtitle:
            self.fig.text(.08,self.y,subtitle,fontsize=8.2,color='#62727c',va='top'); self.y-=.03
        self.y-=.012
    def ensure(self,needed):
        if self.y-needed < .065: self.start(self.title+' — continuação')
    def paragraph(self,label,text,width=101):
        text=plain(text)
        if not text: return
        self.ensure(.05); self.fig.text(.085,self.y,label,fontsize=9.5,weight='bold',color='#235d85',va='top'); self.y-=.023
        for p in text.split('\n'):
            lines=textwrap.wrap(p,width=width,break_long_words=True,break_on_hyphens=False) or ['']
            for line in lines:
                self.ensure(.017); self.fig.text(.085,self.y,line,fontsize=8.5,color='#253746',va='top'); self.y-=.015
            self.y-=.004
        self.y-=.008
    def image(self,png):
        self.ensure(.31)
        ax=self.fig.add_axes([.08,self.y-.28,.84,.27]); ax.imshow(Image.open(io.BytesIO(base64.b64decode(png)))); ax.axis('off'); self.y-=.29
    def close(self):
        if self.fig is not None: self.pdf.savefig(self.fig); plt.close(self.fig); self.fig=None


def export_standard():
    reg=pd.read_csv(DATA)
    cols=['experiment_id','algorithm','scenario','status','config','cv_roc_auc_mean','cv_roc_auc_std','cv_average_precision_mean','train_roc_auc','validation_roc_auc','validation_average_precision','validation_pr_auc','validation_accuracy','validation_balanced_accuracy','validation_precision','validation_recall','validation_f1','validation_f2','validation_specificity','validation_ks','validation_mcc','validation_brier_score','validation_log_loss','validation_tn','validation_fp','validation_fn','validation_tp','validation_threshold']
    out=reg.reindex(columns=cols)
    target=ROOT/'reports/quadro_padronizado_regressao_logistica.csv'
    out.to_csv(target,index=False,encoding='utf-8')
    return out


def main():
    g4=studies('04_feature_engineering.ipynb'); g5=studies('05_logistic_regression.ipynb')
    if len(g4)!=16 or len(g5)!=13: raise ValueError(f'Gráficos esperados 16 e 13; encontrados {len(g4)} e {len(g5)}. Confira as saídas salvas.')
    metadata=json.loads((ROOT/'data/processed/preprocessing_metadata.json').read_text(encoding='utf-8'))
    if metadata['dimensoes']['aplicacao'] != [3000,71] or metadata['dimensoes']['comportamental'] != [664,113]:
        raise ValueError('As dimensões mudaram; atualize o texto descritivo e confira as saídas dos notebooks antes de regenerar o relatório.')
    table=export_standard(); reg=pd.read_csv(DATA)
    mpath=sorted((ROOT/'models/logistic_regression/champions/logistic_regression').glob('run_*/champions.json'))[-1]
    champions=json.loads(mpath.read_text(encoding='utf-8'))
    bootstrap=json.loads((ROOT/'reports/experiments/logistic_regression/bootstrap_validacao.json').read_text(encoding='utf-8'))
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    with PdfPages(OUTPUT,metadata={'Title':'Estudos e resultados padronizados — Praso','Author':'CIN0144 • Projeto Praso'}) as pdf:
        d=Document(pdf); d.start('Estudos e resultados — Praso','Notebook 04, regressão logística e padrão para próximos algoritmos')
        d.paragraph('Objetivo',f'Explicar o que mudou em cada estudo, apresentar os gráficos e resultados disponíveis e registrar sugestões para modelagem. O relatório reproduz os {len(g4)} gráficos salvos no notebook 04 e os {len(g5)} gráficos do notebook 05. Resultados são de treino e validação; o teste está reservado.')
        d.paragraph('Estrutura dos cenários','A: 3.000 clientes e atributos de aplicação. B: 664 clientes com pedidos, com atributos de aplicação apenas. C: os mesmos 664 clientes de B, com atributos de aplicação e pedidos. B é um recorte da tabela de aplicação; B e C têm os mesmos clientes e partições. A e C não são comparações diretas na mesma população.')
        d.paragraph('Como eleger os modelos','Há duas finalidades: A é o candidato de aplicação para clientes novos; C é o candidato comportamental para clientes com histórico, ainda retrospectivo e exploratório. B é uma comparação de apoio e não precisa ser eleito como modelo final. Os candidatos de regressão logística ainda não são vencedores finais entre algoritmos.')
        d.paragraph('Limites essenciais','O estudo comportamental é retrospectivo: datas do score, desfecho e disponibilidade dos atrasos não estão na base. Não é possível comprovar atividade nos 30 dias anteriores ao score, ausência de vazamento ou validade prospectiva. Padrões e coeficientes são associações, não provas de causalidade.')
        d.paragraph('Como interpretar','ROC-AUC e Average Precision medem ordenação; precisão e recall dependem do limiar. Brier e log loss avaliam probabilidades, e valores menores são melhores. As tabelas que usam limiar 0,5 identificam essa condição. Gráficos são extraídos das saídas salvas nos notebooks; a data e a origem são os arquivos locais.')
        d.start('O que foi construído na etapa 2')
        d.paragraph('Preparação determinística','3.000 clientes e 1.977 pedidos. As faixas de idade, capital, valor e atraso permaneceram categorias, sem pontos médios. Indicadores de disponibilidade foram criados antes do preenchimento das plataformas; credores ausentes viraram listas vazias; faixas positivas de atraso são atraso e (-100, 0] significa em dia ou antecipado.')
        d.paragraph('Features e população','Aplicação: 3.000 linhas e 71 colunas, incluindo ID e alvo. Comportamental: 664 linhas e 113 colunas. Foram geradas features de credores, negativação, CNAE, cobertura digital, volume, pagamento, faixas e intervalos entre dias de entrega. ID e alvo não entram no modelo.')
        d.paragraph('Revalidações e problemas','1.433 pedidos atrasados, 543 em dia/antecipados e um desconhecido. Os IDs são únicos e não há pedidos sem cadastro correspondente. Cinco registros resultam em mais de cinco segmentos após separação por vírgula, em divergência com a documentação; confirme com a fonte. A maior parte dos clientes comportamentais tem três pedidos observados, possivelmente por limitação de extração.')
        d.paragraph('Qualidade e redundância no treino','Após as convenções de preenchimento, o notebook não encontrou valores ausentes no treino de aplicação; isso não significa que as fontes originais estavam completas. O diagnóstico identificou pares idênticos, inclusive cnae_codigo e cnae_subclasse e indicadores de presença digital. A coluna de credores desconhecidos é constante no treino por construção, mas pode ser útil na inferência; não a descarte automaticamente.')
        d.paragraph('Divisão mantida','Aplicação: treino 1.442/658, validação 309/141, teste 309/141 (classes 0/1). B/C: treino 359/95, validação 86/25, teste 81/18. A composição de teste é apenas conferência de suporte: não há previsões ou métricas de teste.')
        for label,collection in [('04 — Engenharia de atributos',g4),('05 — Regressão logística',g5)]:
            for i,study in enumerate(collection,1):
                d.start(f'{label} | Gráfico {i:02d}',study['title'])
                d.image(study['png'])
                d.paragraph('O que o estudo investiga',study['intro'])
                d.paragraph('Mudanças feitas',study['change'])
                result_lines=study['result'].strip().splitlines()
                excerpt='\n'.join(result_lines[:6])
                if len(result_lines)>6: excerpt+='\n[Demais linhas e tabela completa disponíveis no notebook.]'
                d.paragraph('Resultados salvos no notebook',excerpt,width=95)
                d.paragraph('Interpretação e sugestões',study['after'])
        d.start('Experimentos selecionados — configurações','Métricas de validação; CV média e desvio no treino')
        ids={'A':['A_D00_prior','A_LR01_baseline','A_LR02_balanced','A_LR07_rare_20','A_LR12_woe','A_LR13_tuned'], 'B':['B_D00_prior','B_LR01_baseline','B_LR10_l2_01','B_LR12_woe','B_LR13_tuned'], 'C':['C_D00_prior','C_LR01_baseline','C_LR10_l2_001','C_LR12_woe_iv','C_LR13_tuned']}
        for s,identifiers in ids.items():
            d.paragraph('Cenário '+s,'Referência: baseline L2 com C=1, lbfgs, sem peso e limiar 0,5. Dummy usa a prevalência. Nas buscas, a configuração vencedora é aquela selecionada por CV no treino.')
            for ident in identifiers:
                rows=reg[(reg.experiment_id==ident)&(reg.status=='concluido')]; row=rows.iloc[-1]; cfg=json.loads(row['config'])
                description=f"Configuração: {json.dumps(cfg,ensure_ascii=False) if cfg else 'baseline L2 C=1, sem balanceamento'}. CV ROC-AUC: {row.cv_roc_auc_mean:.4f} ± {row.cv_roc_auc_std:.4f}. Validação: ROC-AUC {row.validation_roc_auc:.4f}; AP {row.validation_average_precision:.4f}; precisão {row.validation_precision:.4f}; recall {row.validation_recall:.4f}; Brier {row.validation_brier_score:.4f}."
                d.paragraph(ident,description,width=98)
        d.start('Padronização para os próximos algoritmos')
        d.paragraph('Mesmo protocolo','Manter manifesto e folds; reconstruir vocabulários e transformações aprendidas somente no treino/fold. Comparar B e C nos mesmos clientes. Escolher candidatos e limiares sem usar o teste; a comparação final ocorre após concluir e congelar os estudos dos algoritmos.')
        d.paragraph('Ficha de cada experimento','Registrar ID, pergunta, referência, população, mudança, o que ficou igual, parâmetros, folds, tempos, versões, resultados por fold, métricas de validação, gráfico, caminho do modelo, ressalvas e decisão. Consulte o README e os registros locais de experimentos.')
        d.paragraph('Respostas e arquivos padronizados','O quadro reports/quadro_padronizado_regressao_logistica.csv reúne métricas agregadas e configurações registradas para referência. O registro detalhado e as previsões de validação ficam locais em reports/experiments, ignorados pelo Git. Não armazene dados pessoais ou probabilidades individuais no relatório público.')
        d.paragraph('O que falta','Seleção SelectKBest/RFE, outras ablações e WoE com encoding out-of-fold não foram concluídos. SMOTENC não foi aplicado porque ainda não foi garantida coerência dos registros sintéticos. O modelo comportamental requer contrato temporal e uma interface geral de inferência antes de uso prospectivo.')
        d.start('Avaliação final da regressão logística','Candidatos por cenário, sem declarar o melhor algoritmo do projeto')
        metrics={}
        for s in 'ABC':
            item=champions[s]; metrics[s]=json.loads((Path(item['modelo']).parent/'metrics.json').read_text(encoding='utf-8'))['validacao']
            d.paragraph('Cenário '+s+' — '+item['id'],f"ROC-AUC de validação {item['validacao_roc_auc']:.4f}; CV {item['cv_roc_auc']:.4f} ± {item['cv_std']:.4f}; AP {metrics[s]['average_precision']:.4f}; recall em 0,5 {metrics[s]['recall']:.4f}; Brier {metrics[s]['brier_score']:.4f}. Modelo escolhido: {item['motivo']}")
        eligible=reg[(reg.algorithm=='LogisticRegression')&(reg.status=='concluido')]
        d.paragraph('Melhores por métrica — regressões não calibradas','Os resultados abaixo são os maiores valores de validação por cenário, exceto Brier, cujo menor valor é melhor. Precisão e recall usam limiar 0,5; o maior valor isolado não define o modelo escolhido e pode ter poucos casos positivos previstos.')
        for s in 'ABC':
            subset=eligible[eligible.scenario==s]
            parts=[]
            for field,label in [('validation_roc_auc','ROC-AUC'),('validation_average_precision','AP'),('validation_precision','precisão'),('validation_recall','recall'),('validation_brier_score','Brier')]:
                valid=subset.dropna(subset=[field]); row=valid.loc[valid[field].idxmin() if field.endswith('brier_score') else valid[field].idxmax()]
                parts.append(f"{label}: {row.experiment_id} ({row[field]:.4f})")
            d.paragraph('Cenário '+s,'; '.join(parts)+'.')
        d.paragraph('Aplicação completa na população pareada',f"O candidato treinado em A, aplicado sem retreino à validação de B, teve ROC-AUC {champions['A_sobre_B']['metricas_validacao']['roc_auc']:.4f} nos mesmos 111 clientes. O treinamento de A é maior que o de B; não se atribui a diferença apenas à configuração.")
        d.paragraph('Comparação correta de B e C',f"B e C compartilham 111 clientes de validação, dos quais 25 são positivos. A ROC-AUC de C menos B foi {bootstrap['C_menos_B']['diferenca_auc']:.4f}; IC bootstrap pareado de 95% [{bootstrap['C_menos_B']['ic95_percentil'][0]:.4f}, {bootstrap['C_menos_B']['ic95_percentil'][1]:.4f}]. O intervalo é condicionado à seleção feita na mesma validação e não elimina possível vazamento temporal.")
        d.paragraph('Calibração e decisão','No cenário C, a calibração isotônica teve o menor Brier entre as três versões do candidato, mas pior log loss do que sigmoid e original; sigmoid teve o menor log loss. Em B, o candidato detectou somente 1 de 25 positivos no limiar 0,5, apesar de precisão de 100%. Não escolha um limiar sem política e custos reais.')
        d.paragraph('Conclusão responsável','C apresentou a maior ROC-AUC de validação dentre os candidatos listados, mas usa população e atributos diferentes de A e pode conter vazamento temporal. Portanto, não existe um único melhor modelo demonstrado para todas as finalidades. A é candidato para clientes novos; C é candidato comportamental retrospectivo; B é comparação de apoio e não exige um modelo final. A comparação entre algoritmos deve ser feita separadamente por finalidade; o teste permanece reservado.')
        d.close()
    print('PDF:',OUTPUT,'| estudos com gráficos:',len(g4),'+',len(g5),'| linhas padronizadas:',len(table))


if __name__=='__main__': main()
