"""Evaluate a simple energy-and-density baseline without using the thesis equations.

This is an empirical engineering baseline, not a first-principles capacitor solver.
It evaluates the same development folds as grouped_evaluation.py. The reserved
slim-line and TDK sets are not read. Run with the project virtual environment.
"""
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LinearRegression
from baseline_exploration import load_csv
from grouped_evaluation import inputs, package, target, grouped_folds, metrics

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / 'Results' / 'exploration'


def energy(rows):
    # C is in microfarads and rated DC voltage is in volts: output in joules.
    return np.asarray([0.5 * inputs(row)[0] * 1e-6 * inputs(row)[1]**2
                       for row in rows]).reshape(-1, 1)


def main():
    rows = [r for r in load_csv(ROOT/'Working data'/'film_capacitors_working.csv')
            if r['series'] in ('MKP1848','MKP1848C') and r['mass_g']]
    if len(rows) != 334 or len({r['part_number'] for r in rows}) != 334:
        raise ValueError('Expected 334 unique development parts')
    original = load_csv(OUTPUT/'grouped_predictions.csv')
    old = {(p['grouping'],p['fold'],p['part_number'],p['target'],p['model']):p
           for p in original}
    predictions=[]
    report={'inputs':['capacitance_uF','rated_DC_voltage_V'],
            'stored_energy_definition':'0.5 * capacitance_uF * 1e-6 * rated_DC_voltage_V**2, in J',
            'method':'linear volume vs energy, then linear mass vs reference volume, with nonnegative slopes and unconstrained intercepts, fitted on training folds and evaluated with predicted volume',
            'scope':'exploratory development folds; no slim-line or TDK evaluation',
            'grouping':{}}
    for group_name,group_fn in [('electrical_specifications',inputs),('body_dimensions',package)]:
        folds,group_count=grouped_folds(rows,group_fn)
        details=[]
        for fold_index,test_indices in enumerate(folds,1):
            test_set=set(test_indices)
            train=[r for i,r in enumerate(rows) if i not in test_set]
            test=[rows[i] for i in test_indices]
            assert not ({group_fn(r) for r in train} & {group_fn(r) for r in test})
            volume_train=np.array([target(r,'body_volume_cm3') for r in train])
            mass_train=np.array([target(r,'mass_g') for r in train])
            volume_model=LinearRegression(positive=True).fit(energy(train),volume_train)
            mass_model=LinearRegression(positive=True).fit(volume_train.reshape(-1,1),mass_train)
            pred_volume=volume_model.predict(energy(test))
            pred_mass=mass_model.predict(pred_volume.reshape(-1,1))
            details.append({'fold':fold_index,'train_rows':len(train),'test_rows':len(test),
                            'volume_intercept_cm3':float(volume_model.intercept_),
                            'volume_slope_cm3_per_J':float(volume_model.coef_[0]),
                            'mass_intercept_g':float(mass_model.intercept_),
                            'mass_slope_g_per_cm3':float(mass_model.coef_[0])})
            for i,row in enumerate(test):
                for name,pred in [('body_volume_cm3',pred_volume[i]),('mass_g',pred_mass[i])]:
                    reference=target(row,name)
                    earlier=old[(group_name,str(fold_index),row['part_number'],name,'power_law')]
                    predictions.append({'grouping':group_name,'fold':fold_index,'part_number':row['part_number'],
                        'series':row['series'],'target':name,'reference':reference,'energy_density_prediction':float(pred),
                        'energy_density_error':float(pred-reference),'power_law_prediction':float(earlier['prediction'])})
        summary={}
        for name in ('mass_g','body_volume_cm3'):
            entries=[r for r in predictions if r['grouping']==group_name and r['target']==name]
            assert len(entries)==334
            y=np.array([r['reference'] for r in entries])
            summary[name]={'energy_density_baseline':metrics(y,np.array([r['energy_density_prediction'] for r in entries])),
                           'power_law_benchmark':metrics(y,np.array([r['power_law_prediction'] for r in entries]))}
        report['grouping'][group_name]={'groups':group_count,'folds':details,'pooled_out_of_fold_metrics':summary}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT/'energy_density_baseline.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    with (OUTPUT/'energy_density_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=predictions[0].keys());w.writeheader();w.writerows(predictions)
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    main()
