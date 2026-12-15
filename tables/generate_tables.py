"""Render the nine paper tables using generated CSVs and original inputs only.

Run from the repository root: python -m tables.generate_tables
Layouts are publication-specific; numerical cells are never copied from the paper.
"""
import csv
import json
from collections import defaultdict
from decimal import Decimal, localcontext
from fractions import Fraction as F
from pathlib import Path

from experiments.calibration import ROOT, read_coefficients
from tables.layouts import HEADERS

NAMES = ('table_01', 'table_02', 'table_03', 'table_04', 'table_05',
         'table_06', 'table_A1', 'table_B2', 'table_B3')
DISPLAY = {'MSE':'MSE', 'MAE':'MAE', 'hinge':'Hinge', 'squared-hinge':'Squared-hinge',
           'q-loss':r'$q$-loss', 'BCE':'BCE', 'cubic':'Cubic', 'sixth-degree':'Sixth-degree'}


def read(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def decimal(value, places=None, trim=False):
    """Exact terminating decimals, or explicit rounding for printed cells."""
    q = F(value)
    with localcontext() as context:
        context.prec = max(80, len(str(abs(q.numerator))) + len(str(q.denominator)) + 10)
        number = Decimal(q.numerator) / Decimal(q.denominator)
        if places is None:
            denominator = q.denominator
            for prime in (2, 5):
                while denominator % prime == 0:
                    denominator //= prime
            if denominator != 1:
                raise ValueError(f'Nonterminating decimal requires rounding: {q}')
            trim = True
            text = format(number, 'f')
        else:
            text = f'{number:.{places}f}'
    return text.rstrip('0').rstrip('.') if trim and '.' in text else text


def frac(value, command='tfrac'):
    q = F(value)
    if q.denominator == 1:
        return str(q.numerator)
    sign = '-' if q < 0 else ''
    return sign + rf'\{command}{{{abs(q.numerator)}}}{{{q.denominator}}}'


def pair(values, command='tfrac'):
    return '(' + ','.join(frac(v, command) for v in values) + ')'


def math(text):
    return '$' + str(text) + '$'


def row(*cells):
    return ' & '.join(map(str, cells)) + r' \\'


def groups(parts):
    return ('\n' + r'\addlinespace[3pt]' + '\n').join('\n'.join(part) for part in parts)


def one(rows, **criteria):
    found = [r for r in rows if all(r[k] == str(v) for k,v in criteria.items())]
    if len(found) != 1:
        raise ValueError(f'Expected one row for {criteria}, found {len(found)}')
    return found[0]


def table_01(csv_dir):
    c = read_coefficients(csv_dir/'polynomial_coefficients.csv')
    # The fixed leading coefficient of the sixth-degree polynomial is in the caption.
    return '\n'.join(row(math(k), math(decimal(c[3][k],6)) if k < len(c[3]) else '---',
                         math(decimal(c[6][k],6))) for k in range(len(c[6])-1))


def table_02(csv_dir, config):
    data = read(csv_dir/'individual_penalty_fidelity.csv')
    ks = config['individual_losses']['binary_precisions']; penalties = config['constraint_penalties']
    mse = [one(data,loss='MSE',K=k,M='')['max_abs_error_exact'] for k in ks]
    if len(set(mse)) == 1:
        krange = math(ks[0]) + '--' + math(ks[-1])
        parts = [[row('MSE', krange, rf'\multicolumn{{{len(penalties)}}}{{l@{{}}}}{{{math(decimal(mse[0]))} (no penalty)}}')]]
    else:
        parts = [[row('MSE' if i==0 else '', k, rf'\multicolumn{{{len(penalties)}}}{{l@{{}}}}{{{math(decimal(e))} (no penalty)}}') for i,(k,e) in enumerate(zip(ks,mse))]]
    for loss in config['penalized_losses']:
        parts.append([row(DISPLAY[loss] if i==0 else '',k,
                          *(decimal(one(data,loss=loss,K=k,M=m)['max_abs_error_exact']) for m in penalties))
                      for i,k in enumerate(ks)])
    return groups(parts)


def table_03(csv_dir, config):
    data = read(csv_dir/'individual_approximation_fidelity.csv')
    ks = config['individual_losses']['binary_precisions']
    parts = []
    for loss in ('q-loss','BCE','cubic','sixth-degree'):
        lines = []
        for i,k in enumerate(ks):
            r = one(data,loss=loss,K=k)
            label = DISPLAY[loss]
            if loss=='BCE':
                label += ' ($y=' + ','.join(map(str,config['individual_losses']['BCE_labels'])) + '$)'
            lines.append(row(label if i==0 else '', k, decimal(r['QUBO_encoded_error']),
                             decimal(r['max_approx_error'],6), decimal(r['RMSE'],6) if r['RMSE'] else '---'))
        parts.append(lines)
    return groups(parts)


def table_04(csv_dir, config):
    data = read(csv_dir/'training_resource_profiles.csv'); minima = read(csv_dir/'training_complete_argmin_sets.csv')
    coarse,fine = config['training']['common_interval_comparisons'][0]
    lines = []
    for loss in (l for t in config['training']['tasks'].values() for l in t['losses']):
        m = config['reference_penalty'] if loss in config['penalized_losses'] else ''
        rs = [one(data,design=d,loss=loss,M=m) for d in (coarse,fine)]
        opt = [r for r in minima if r['design']==coarse and r['loss']==loss and r['M']==str(m) and r['objective']=='direct']
        if not opt: raise ValueError('Missing generated minimizers')
        pairs = ', '.join(pair((r['w_exact'],r['b_exact']), 'frac') for r in opt)
        ratio = F(rs[0]['ratio_exact'])
        ratio_tex = f'{ratio.numerator:,}'.replace(',',r'{,}') if ratio.denominator==1 else frac(ratio)
        lines.append(row(DISPLAY[loss],math(frac(opt[0]['min_risk_exact'],'frac')),math(pairs),
                         *(math(r['model_parameter_bits']+'+'+r['auxiliary_bits']) for r in rs),
                         *(r['interactions'] for r in rs),*(decimal(r['density_exact'],3) for r in rs),
                         decimal(rs[0]['log2_ratio'],2),math(ratio_tex)))
    return '\n'.join(lines)


def table_05(csv_dir, config):
    data = read(csv_dir/'training_penalty_sensitivity.csv'); models = read(csv_dir/'training_all_models_exact.csv')
    design = config['training']['penalty_sensitivity_encoding']; parts = []
    for loss in config['penalized_losses']:
        lines = []
        for i,m in enumerate(config['constraint_penalties']):
            r = one(data,loss=loss,M=m)
            pairs = json.loads(r['qubo_optimal_pairs'])
            risks = [one(models,design=design,loss=loss,M=m,w_exact=w,b_exact=b)['direct_risk_exact'] for w,b in pairs]
            lines.append(row(DISPLAY[loss] if i==0 else '',m,math(frac(r['max_abs_error_exact'])),
                             math(frac(r['signed_min_gap_exact'])),math(', '.join(pair(p) for p in pairs)),
                             math(', '.join(frac(v) for v in risks)),math(r'\checkmark' if r['same_complete_argmin_set']=='True' else r'\times')))
        parts.append(lines)
    return groups(parts)


def table_06(csv_dir, config):
    data = read(csv_dir/'training_common_intervals.csv'); parts = []
    for loss in (l for t in config['training']['tasks'].values() for l in t['losses']):
        lines = []
        for i,(coarse,fine) in enumerate(config['training']['common_interval_comparisons']):
            r = one(data,loss=loss,coarse_design=coarse,fine_design=fine)
            lo,hi = r['common_interval'][1:-1].split(',')
            finer = frac(r['min_4bit_exact'])
            if F(r['delta_4_minus_3_exact']) < 0:
                finer = r'\boldsymbol{'+finer+'}'
            lines.append(row(DISPLAY[loss] if i==0 else '',math('['+frac(lo)+','+frac(hi)+']'),
                             math(frac(r['min_3bit_exact'])),math(finer),r['optimal_models_3bit'],r['optimal_models_4bit']))
        parts.append(lines)
    return groups(parts)


def table_A1(config):
    enc = config['individual_losses']['encodings']
    quantities = [('residual',r'Residual ($r$)'),('margin',r'Margin ($m$)'),('BCE_score',r'BCE score ($\eta$)'),
                  ('nonnegative_auxiliary',r'Auxiliaries ($u,v,\xi$)'),('q_t',r'$q$-loss ($t$)')]
    lines=[]
    for key,label in quantities:
        lo,hi = map(F,enc[key]['interval']); closed = enc[key]['upper_included']
        denominator = '(2^K-1)' if closed else '2^K'
        lines.append(row(label,math(frac(lo)),math(frac(hi-lo)+'/'+denominator),
                         math('['+frac(lo)+','+frac(hi)+(']' if closed else ')'))))
    t=enc['hinge_t']; values=sorted(F(t['offset'])+F(t['step'])*i for i in range(2**t['bits']))
    lines.append(row(f'Hinge ($t$, {t["bits"]} bit)',math(frac(t['offset'])),math(frac(t['step'])),
                     math(r'\{'+','.join(frac(v) for v in values)+r'\}')))
    return '\n'.join(lines)


def table_B2(root, config):
    tasks=config['training']['tasks']; reg=read(root/tasks['regression']['dataset']); cls=read(root/tasks['classification']['dataset'])
    parts=[]
    for split in ('train','test'):
        lines=[]
        for i,r in enumerate(v for v in reg if v['split']==split):
            c=one(cls,split=split,index=r['index'])
            def data_pair(d, classification=False):
                y=decimal(d['y']); y='+'+y if classification and F(d['y'])>0 else y
                return math('('+decimal(d['x'])+','+y+')')
            lines.append(row(split.title() if i==0 else '',r['index'],data_pair(r),data_pair(c,True)))
        parts.append('\n'.join(lines))
    return ('\n'+r'\midrule'+'\n').join(parts)


def table_B3(csv_dir, config):
    data=read(csv_dir/'individual_resources.csv'); ks=config['individual_losses']['binary_precisions']; parts=[]
    for loss in config['individual_losses']['losses']:
        penalties=config['constraint_penalties'] if loss in config['penalized_losses'] else ['']
        labels=config['individual_losses']['BCE_labels'] if loss=='BCE' else ['']
        lines=[]
        for m in penalties:
            for label in labels:
                rs=[one(data,loss=loss,K=k,M=m,label=label) for k in ks]
                setting=math(f'M={m}') if m!='' else (math(f'y={label}') if label!='' else '---')
                def extrema(r):
                    minimum=decimal(r['min_abs_exact'],9,True) if loss in ('cubic','sixth-degree') else decimal(r['min_abs_exact'])
                    maximum=decimal(r['max_abs_exact'],6,True) if loss in ('q-loss','cubic','sixth-degree') else decimal(r['max_abs_exact'])
                    return math('('+minimum+r',\ '+maximum+')')
                lines.append(row(DISPLAY[loss] if not lines else '',setting,*(extrema(r) for r in rs)))
        parts.append(lines)
    tail=[r'\midrule',r'\multicolumn{'+str(2+len(ks))+r'}{@{}l}{Quadratization penalties $\lambda_R$} \\',r'\midrule']
    for loss in ('cubic','sixth-degree'):
        tail.append(row(DISPLAY[loss],'---',*(math(decimal(one(data,loss=loss,K=k,M='',label='')['lambda_R_exact'],6,True)) for k in ks)))
    return groups(parts)+'\n'+'\n'.join(tail)


def run(config, root=ROOT):
    root=Path(root); csv_dir=root/'results/csv'; output=root/'results/tables'; output.mkdir(parents=True,exist_ok=True)
    # These layouts are specific to the study.
    # Reject structural changes that require different column headings or captions.
    if config['individual_losses']['binary_precisions'] != [4,5,6] or config['constraint_penalties'] != [1,10,100]:
        raise ValueError('Paper table layout expects the published precision and penalty sets')
    bodies=(table_01(csv_dir),table_02(csv_dir,config),table_03(csv_dir,config),table_04(csv_dir,config),
            table_05(csv_dir,config),table_06(csv_dir,config),table_A1(config),table_B2(root,config),table_B3(csv_dir,config))
    headers=list(HEADERS)
    # Caption parameters are inputs, not results; keep these consistent with configuration.
    spec=config['polynomial_calibration']
    headers[0]=headers[0].replace(r'\omega=0.01',r'\omega='+decimal(spec['sixth_degree_leading_coefficient'])).replace('with 12 decimal places',f'with {spec["coefficient_decimal_places"]} decimal places')
    headers[3]=headers[3].replace('M=100','M='+str(config['reference_penalty']))
    # Derive the experiment counts printed in the captions from the generated data.
    design=config['training']['penalty_sensitivity_encoding']
    verification=read(csv_dir/'training_objective_verification.csv')
    baseline_counts={r['models'] for r in verification if r['design']==design}
    if len(baseline_counts)!=1:
        raise ValueError('Inconsistent parameter-grid counts')
    headers[4]=headers[4].replace('@BASELINE_MODELS@',baseline_counts.pop())
    if any(len(json.loads(r['qubo_optimal_pairs']))!=1 for r in read(csv_dir/'training_penalty_sensitivity.csv')):
        headers[4]=headers[4].replace('The unique QUBO minimizing pair is','Each QUBO minimizing pair is')
    common=read(csv_dir/'training_common_intervals.csv')
    encodings={e['name']:e for e in config['training']['parameter_encodings']}
    for level, field, design_field in [('COARSE','models_3bit','coarse_design'),('FINE','models_4bit','fine_design')]:
        counts={r[field] for r in common}
        steps={encodings[r[design_field]]['step'] for r in common}
        if len(counts)!=1 or len(steps)!=1:
            raise ValueError('Common-interval caption requires equal grid sizes and steps')
        headers[5]=headers[5].replace('@'+level+'_MODELS@',counts.pop()).replace('@'+level+'_STEP@',str(steps.pop()))
    datasets=[read(root/t['dataset']) for t in config['training']['tasks'].values()]
    words=('zero','one','two','three','four','five','six','seven','eight','nine','ten')
    for split in ('train','test'):
        counts={sum(r['split']==split for r in data) for data in datasets}
        if len(counts)!=1:
            raise ValueError('Dataset caption requires equal split sizes')
        count=counts.pop()
        headers[7]=headers[7].replace('@'+split.upper()+'_COUNT@',words[count] if count<len(words) else str(count))
    for i,(name,header,body) in enumerate(zip(NAMES,headers,bodies)):
        environment='tabular*' if i==0 else 'tabular'
        table='table*' if header.startswith(r'\begin{table*}') else 'table'
        (output/(name+'.tex')).write_text(header+body+'\n'+r'\bottomrule'+'\n'+r'\end{'+environment+'}\n'+r'\end{'+table+'}\n',encoding='utf-8')
    return [output/(name+'.tex') for name in NAMES]


def main():
    paths=run(json.loads((ROOT/'config.json').read_text(encoding='utf-8')))
    print(f'Generated {len(paths)} LaTeX tables')

if __name__=='__main__':
    main()
