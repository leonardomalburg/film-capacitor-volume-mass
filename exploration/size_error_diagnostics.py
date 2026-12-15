"""Diagnose out-of-fold errors by body size, without fitting on test folds.

The known-volume diagnostic is a separate scenario, not an early-design result.
"""
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LinearRegression
from baseline_exploration import load_csv
from grouped_evaluation import inputs, package, target, grouped_folds

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'Results' / 'exploration'
BINS=[(0,15),(15,30),(30,60),(60,120),(120,float('inf'))]


def stats(actual,pred):
    err=pred-actual
    return {'mae':float(np.mean(np.abs(err))),'median_absolute_percentage_error':float(np.median(np.abs(err)/actual)*100),
            'median_signed_percentage_error':float(np.median(err/actual)*100),'p90_absolute_percentage_error':float(np.quantile(np.abs(err)/actual,.9)*100)}


def main():
    rows=[r for r in load_csv(ROOT/'Working data'/'film_capacitors_working.csv') if r['series'] in ('MKP1848','MKP1848C') and r['mass_g']]
    if len(rows)!=334: raise ValueError('Unexpected development data')
    ref=load_csv(OUT/'energy_refinement_predictions.csv')
    lookup={(p['grouping'],p['fold'],p['part_number'],p['target'],p['model']):p for p in ref}
    details=[]
    for group,group_fn in [('electrical_specifications',inputs),('body_dimensions',package)]:
        folds,_=grouped_folds(rows,group_fn)
        for fold_index,test_indices in enumerate(folds,1):
            test_ids=set(test_indices)
            train=[r for i,r in enumerate(rows) if i not in test_ids]
            test=[rows[i] for i in test_indices]
            volume_train=np.array([target(r,'body_volume_cm3') for r in train])
            mass_train=np.array([target(r,'mass_g') for r in train])
            mass_model=LinearRegression().fit(np.log(volume_train).reshape(-1,1),np.log(mass_train))
            for row in test:
                part=row['part_number']; vol=target(row,'body_volume_cm3'); mass=target(row,'mass_g')
                pv=lookup[(group,str(fold_index),part,'body_volume_cm3','curved_energy_voltage')]
                pm=lookup[(group,str(fold_index),part,'mass_g','curved_energy_voltage')]
                oracle=float(np.exp(mass_model.predict(np.log([[vol]]))[0]))
                details.append({'evaluation':group,'fold':fold_index,'part_number':part,'series':row['series'],
                    'capacitance_uF':float(row['capacitance_uF']),'rated_voltage_V':float(row['rated_voltage_V']),
                    'reference_volume_cm3':vol,'reference_mass_g':mass,'effective_mass_per_box_volume_g_cm3':mass/vol,
                    'curved_predicted_volume_cm3':float(pv['prediction']),
                    'curved_predicted_mass_g':float(pm['prediction']),
                    'diagnostic_mass_using_reference_volume_g':oracle,
                    'mass_error_curved_g':float(pm['prediction'])-mass,'mass_error_known_volume_g':oracle-mass,
                    'volume_error_curved_cm3':float(pv['prediction'])-vol,
                    'power_law_predicted_mass_g':float(pm['power_law_prediction']),
                    'linear_energy_predicted_mass_g':float(pm['linear_energy_prediction'])})
    report={'note':'Size groups use reference volume only for diagnosis. Known-volume predictions answer a different use case and are not an early-design score.',
            'reserved_sets':'MKP1848S and TDK are not used','bins':{}}
    for group in ('electrical_specifications','body_dimensions'):
        report['bins'][group]=[]
        for low,high in BINS:
            entries=[r for r in details if r['evaluation']==group and low<=r['reference_volume_cm3']<high]
            if not entries:continue
            v=np.array([r['reference_volume_cm3'] for r in entries]);m=np.array([r['reference_mass_g'] for r in entries])
            cm=np.array([r['curved_predicted_mass_g'] for r in entries]);cv=np.array([r['curved_predicted_volume_cm3'] for r in entries]);oracle=np.array([r['diagnostic_mass_using_reference_volume_g'] for r in entries])
            report['bins'][group].append({'reference_volume_cm3':f'{low} to {high if np.isfinite(high) else "inf"}',
              'n':len(entries),'unique_packages':len({package(next(row for row in rows if row['part_number']==r['part_number'])) for r in entries}),
              'effective_density_median':float(np.median(m/v)),'effective_density_min':float(np.min(m/v)),'effective_density_max':float(np.max(m/v)),
              'curved_mass':stats(m,cm),'curved_volume':stats(v,cv),'known_volume_mass_diagnostic':stats(m,oracle)})
    with (OUT/'size_error_diagnostics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=details[0].keys());w.writeheader();w.writerows(details)
    (OUT/'size_error_diagnostics.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
