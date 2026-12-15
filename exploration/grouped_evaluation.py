"""Compare simple models with grouped development-data cross-validation.

Only MKP1848 and MKP1848C rows are used. The slim-line series and the
TDK records stay reserved. Run: python grouped_evaluation.py
"""
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from baseline_exploration import load_csv, number

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / 'Results' / 'exploration'


def inputs(row):
    return (number(row, 'capacitance_uF'), number(row, 'rated_voltage_V'))


def package(row):
    return tuple(number(row, field) for field in ('width_mm','height_mm','length_mm'))


def target(row, name):
    return number(row, 'mass_g') if name == 'mass_g' else np.prod(package(row)) / 1000.0


def grouped_folds(rows, group_fn, n_folds=5):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[group_fn(row)].append(i)
    if len(groups) < n_folds:
        raise ValueError('Too few groups for requested folds')
    bins = [[] for _ in range(n_folds)]
    # Assign the largest groups first, with deterministic tie breaking.
    for key, indices in sorted(groups.items(), key=lambda item: (-len(item[1]), item[0])):
        destination = min(range(n_folds), key=lambda i: (len(bins[i]), i))
        bins[destination].extend(indices)
    return bins, len(groups)


def metrics(y, pred):
    error = np.abs(pred-y)
    return {'mae': float(np.mean(error)),
            'median_absolute_percentage_error': float(np.median(error / y)*100),
            'p90_absolute_percentage_error': float(np.percentile(error / y,90)*100)}


def main():
    rows = [r for r in load_csv(ROOT/'Working data'/'film_capacitors_working.csv')
            if r['series'] in ('MKP1848','MKP1848C') and r['mass_g']]
    if len(rows) != 334 or len({r['part_number'] for r in rows}) != 334:
        raise ValueError('Expected 334 unique development part patterns')
    results = {'development_rows':len(rows),
               'reserved_sets':'MKP1848S and checked TDK parts are not used in this analysis',
               'models':{'median':'training median',
                         'power_law':'linear least squares on log(C), log(V), and log(target)',
                         'nearest_neighbors':'geometric mean of five closest training targets, with training-only standardization of log(C) and log(V)'},
               'grouping':{}}
    predictions=[]
    for group_name,group_fn in [('electrical_specifications', inputs),('body_dimensions',package)]:
        folds,group_count=grouped_folds(rows,group_fn)
        details=[]
        for fold_index,test_indices in enumerate(folds):
            test_set=set(test_indices)
            train_indices=[i for i in range(len(rows)) if i not in test_set]
            train=[rows[i] for i in train_indices]
            test=[rows[i] for i in test_indices]
            assert not ({group_fn(r) for r in train} & {group_fn(r) for r in test})
            train_specs={inputs(r) for r in train}
            train_packages={package(r) for r in train}
            xtr=np.log(np.array([inputs(r) for r in train]))
            xte=np.log(np.array([inputs(r) for r in test]))
            mean=xtr.mean(axis=0)
            scale=xtr.std(axis=0)
            if np.any(scale==0): raise ValueError('Constant predictor in a training fold')
            distances=np.sum((((xte[:,None,:]-mean)/scale)-((xtr[None,:,:]-mean)/scale))**2,axis=2)
            nearest=np.argsort(distances,axis=1,kind='stable')[:,:5]
            fold_detail={'fold':fold_index+1,'train_rows':len(train),'test_rows':len(test),
                         'test_rows_with_seen_input_pair':sum(inputs(r) in train_specs for r in test),
                         'test_rows_with_seen_package':sum(package(r) in train_packages for r in test),
                         'test_rows_outside_training_input_range':int(np.sum(np.any((xte<xtr.min(axis=0))|(xte>xtr.max(axis=0)),axis=1)))}
            details.append(fold_detail)
            Xtr=np.column_stack((np.ones(len(train)),xtr))
            Xte=np.column_stack((np.ones(len(test)),xte))
            for name in ('mass_g','body_volume_cm3'):
                ytr=np.array([target(r,name) for r in train])
                yte=np.array([target(r,name) for r in test])
                coef=np.linalg.lstsq(Xtr,np.log(ytr),rcond=None)[0]
                models={'median':np.full(len(test),np.median(ytr)),
                        'power_law':np.exp(Xte@coef),
                        'nearest_neighbors':np.exp(np.mean(np.log(ytr[nearest]),axis=1))}
                for model,ypred in models.items():
                    for row,actual,pred in zip(test,yte,ypred):
                        predictions.append({'grouping':group_name,'fold':fold_index+1,'part_number':row['part_number'],
                                            'series':row['series'],'target':name,'model':model,
                                            'reference':float(actual),'prediction':float(pred)})
        summary={}
        for name in ('mass_g','body_volume_cm3'):
            summary[name]={}
            for model in ('median','power_law','nearest_neighbors'):
                items=[r for r in predictions if r['grouping']==group_name and r['target']==name and r['model']==model]
                assert len(items)==len(rows)
                summary[name][model]=metrics(np.array([r['reference'] for r in items]),np.array([r['prediction'] for r in items]))
        results['grouping'][group_name]={'groups':group_count,'folds':details,'pooled_out_of_fold_metrics':summary}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT/'grouped_evaluation.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf-8')
    with (OUTPUT/'grouped_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=predictions[0].keys());writer.writeheader();writer.writerows(predictions)
    # One row per part and evaluation makes both targets easy to inspect.
    originals = {row['part_number']: row for row in rows}
    comparison = {}
    for prediction in predictions:
        model = prediction['model']
        if model == 'median':
            continue
        part = prediction['part_number']
        original = originals[part]
        key = (prediction['grouping'], part)
        entry = comparison.setdefault(key, {
            'evaluation': prediction['grouping'], 'fold': prediction['fold'],
            'part_number': part, 'series': original['series'],
            'capacitance_uF': original['capacitance_uF'],
            'rated_DC_voltage_V': original['rated_voltage_V']})
        target_name = 'mass_g' if prediction['target'] == 'mass_g' else 'volume_cm3'
        actual, predicted = prediction['reference'], prediction['prediction']
        entry['reference_' + target_name] = round(actual, 4)
        entry[model + '_predicted_' + target_name] = round(predicted, 4)
        entry[model + '_error_' + target_name] = round(predicted - actual, 4)
        entry[model + '_error_pct_' + target_name] = round(100 * (predicted - actual) / actual, 2)
    fields = ['evaluation', 'fold', 'part_number', 'series', 'capacitance_uF', 'rated_DC_voltage_V']
    for target_name in ('mass_g', 'volume_cm3'):
        fields.append('reference_' + target_name)
        for model in ('power_law', 'nearest_neighbors'):
            fields += [model + '_predicted_' + target_name, model + '_error_' + target_name,
                       model + '_error_pct_' + target_name]
    assert len(comparison) == 2 * len(rows)
    with (OUTPUT/'prediction_comparison.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(comparison.values())
    fig,axes=plt.subplots(2,2,figsize=(10,8),constrained_layout=True)
    for i,group_name in enumerate(('electrical_specifications','body_dimensions')):
        for j,name in enumerate(('mass_g','body_volume_cm3')):
            ax=axes[i,j]
            for model,label in [('power_law','Power law'),('nearest_neighbors','5 nearest neighbors')]:
                a=[r for r in predictions if r['grouping']==group_name and r['target']==name and r['model']==model]
                ax.scatter([r['reference'] for r in a],[r['prediction'] for r in a],s=12,alpha=.45,label=label)
            lo,hi=ax.get_xlim(); lo=max(0,lo); hi=max(hi,ax.get_ylim()[1]); ax.plot([lo,hi],[lo,hi],color='black',linewidth=1)
            ax.set_xlabel('Reference '+ ('mass (g)' if name=='mass_g' else 'volume (cm³)'))
            ax.set_ylabel('Predicted '+ ('mass (g)' if name=='mass_g' else 'volume (cm³)'))
            ax.set_title('Held-out '+ ('specifications' if i==0 else 'packages'))
            ax.grid(alpha=.2)
            if i==0 and j==0: ax.legend(fontsize=8)
    fig.savefig(OUTPUT/'grouped_predictions.png',dpi=180)
    plt.close(fig)
    print(json.dumps(results,indent=2))

if __name__=='__main__':
    main()
