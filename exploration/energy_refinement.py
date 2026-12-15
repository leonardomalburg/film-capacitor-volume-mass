"""Evaluate fixed energy-guided models on the existing development folds.

The polynomial is applied to log stored energy, not the thesis polynomial in
C and U. Volume is estimated first. Mass is then estimated from predicted
volume. MKP1848S and TDK are reserved and never read by this analysis.
"""
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from baseline_exploration import load_csv
from grouped_evaluation import inputs, package, target, grouped_folds, metrics
from energy_density_baseline import energy

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / 'Results' / 'exploration'


def main():
    rows=[r for r in load_csv(ROOT/'Working data'/'film_capacitors_working.csv')
          if r['series'] in ('MKP1848','MKP1848C') and r['mass_g']]
    if len(rows)!=334 or len({r['part_number'] for r in rows})!=334:
        raise ValueError('Unexpected development data')
    baseline=load_csv(OUTPUT/'energy_density_predictions.csv')
    previous={(r['grouping'],r['fold'],r['part_number'],r['target']):r for r in baseline}
    predictions=[]
    report={'inputs':'capacitance in microfarads, rated voltage in volts',
            'note':'Development comparison, not final performance. No reserved data was used.',
            'models':{'energy_power':'log volume linear in log energy; log mass linear in log predicted volume',
                      'curved_energy_voltage':'log volume ridge regression using standardized log energy, its square, and standardized log voltage; log mass linear in log predicted volume',
                      'regularization':'fixed Ridge alpha=1, no hyperparameter tuning',
                      'mass_model':'log mass vs log reference volume fitted on training, predicted volume used in test'},
            'grouping':{}}
    for group_name,group_fn in [('electrical_specifications',inputs),('body_dimensions',package)]:
        folds,group_count=grouped_folds(rows,group_fn)
        details=[]
        for fold_index,test_indices in enumerate(folds,1):
            test_ids=set(test_indices)
            train=[r for i,r in enumerate(rows) if i not in test_ids]
            test=[rows[i] for i in test_indices]
            assert not ({group_fn(r) for r in train}&{group_fn(r) for r in test})
            vol=np.array([target(r,'body_volume_cm3') for r in train])
            mass=np.array([target(r,'mass_g') for r in train])
            etr=np.log(energy(train)); ete=np.log(energy(test))
            vtr=np.log(np.array([inputs(r)[1] for r in train])).reshape(-1,1)
            vte=np.log(np.array([inputs(r)[1] for r in test])).reshape(-1,1)
            simple=LinearRegression().fit(etr,np.log(vol))
            pred_simple=np.exp(simple.predict(ete))
            scaler=StandardScaler().fit(np.column_stack((etr,vtr)))
            tr=scaler.transform(np.column_stack((etr,vtr)))
            te=scaler.transform(np.column_stack((ete,vte)))
            Xtr=np.column_stack((tr[:,0],tr[:,0]**2,tr[:,1]))
            Xte=np.column_stack((te[:,0],te[:,0]**2,te[:,1]))
            curved=Ridge(alpha=1.0).fit(Xtr,np.log(vol))
            pred_curved=np.exp(curved.predict(Xte))
            mass_model=LinearRegression().fit(np.log(vol).reshape(-1,1),np.log(mass))
            details.append({'fold':fold_index,'train_rows':len(train),'test_rows':len(test),
                            'energy_power_exponent':float(simple.coef_[0]),
                            'mass_volume_log_exponent':float(mass_model.coef_[0])})
            for i,row in enumerate(test):
                for name in ('body_volume_cm3','mass_g'):
                    reference=target(row,name)
                    earlier=previous[(group_name,str(fold_index),row['part_number'],name)]
                    for label,pred_v in [('energy_power',pred_simple[i]),('curved_energy_voltage',pred_curved[i])]:
                        prediction=pred_v if name=='body_volume_cm3' else float(np.exp(mass_model.predict(np.log([[pred_v]]))[0]))
                        predictions.append({'grouping':group_name,'fold':fold_index,'part_number':row['part_number'],
                         'series':row['series'],'target':name,'reference':reference,'model':label,'prediction':float(prediction),
                         'error':float(prediction-reference),'power_law_prediction':float(earlier['power_law_prediction']),
                         'linear_energy_prediction':float(earlier['energy_density_prediction'])})
        summary={}
        for name in ('mass_g','body_volume_cm3'):
            summary[name]={}
            for model in ('energy_power','curved_energy_voltage'):
                entries=[x for x in predictions if x['grouping']==group_name and x['target']==name and x['model']==model]
                assert len(entries)==334
                summary[name][model]=metrics(np.array([x['reference'] for x in entries]),np.array([x['prediction'] for x in entries]))
        report['grouping'][group_name]={'groups':group_count,'folds':details,'pooled_metrics':summary}
    (OUTPUT/'energy_refinement.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    with (OUTPUT/'energy_refinement_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=predictions[0].keys());w.writeheader();w.writerows(predictions)
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
