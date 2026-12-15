"""Development-only shell sensitivity study for mass and body volume.

The five-sided shell is an idealized scenario, not measured construction.
The known-dimensions diagnostic is not an early-design performance result.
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
OUT = ROOT / 'Results' / 'exploration'
THICKNESSES=(0.5,1.0) # mm, sensitivity scenarios from construction examples


def box_parts(dimensions, thickness):
    dims=np.asarray(dimensions,dtype=float)
    width,height,length=dims[:,0],dims[:,1],dims[:,2]
    if np.any(width<=2*thickness) or np.any(length<=2*thickness) or np.any(height<=thickness):
        raise ValueError('Scenario wall thickness does not fit the package')
    total=width*height*length/1000.0
    inner=(width-2*thickness)*(length-2*thickness)*(height-thickness)/1000.0
    return np.column_stack((inner,total-inner))


def design(train,test):
    e_train=np.log(energy(train)); e_test=np.log(energy(test))
    v_train=np.log(np.array([inputs(r)[1] for r in train])).reshape(-1,1)
    v_test=np.log(np.array([inputs(r)[1] for r in test])).reshape(-1,1)
    scaler=StandardScaler().fit(np.column_stack((e_train,v_train)))
    ztr=scaler.transform(np.column_stack((e_train,v_train)))
    zte=scaler.transform(np.column_stack((e_test,v_test)))
    return (np.column_stack((ztr[:,0],ztr[:,0]**2,ztr[:,1])),
            np.column_stack((zte[:,0],zte[:,0]**2,zte[:,1])))


def main():
    rows=[r for r in load_csv(ROOT/'Working data'/'film_capacitors_working.csv')
          if r['series'] in ('MKP1848','MKP1848C') and r['mass_g']]
    if len(rows)!=334 or len({r['part_number'] for r in rows})!=334:
        raise ValueError('Unexpected development data')
    earlier=load_csv(OUT/'energy_refinement_predictions.csv')
    previous={(r['grouping'],r['fold'],r['part_number'],r['target'],r['model']):r for r in earlier}
    result={'scenario':'idealized open five-sided case, constant wall thickness, H is open direction',
            'note':'Effective fitted coefficients are not verified material densities; no known test dimensions used in early-design predictions.',
            'grouping':{}}
    predictions=[]
    for group_name,group_fn in [('electrical_specifications',inputs),('body_dimensions',package)]:
        folds,_=grouped_folds(rows,group_fn)
        fitted=[]
        for fold_index,test_indices in enumerate(folds,1):
            test_ids=set(test_indices)
            train=[r for i,r in enumerate(rows) if i not in test_ids]
            test=[rows[i] for i in test_indices]
            assert not ({group_fn(r) for r in train}&{group_fn(r) for r in test})
            trdims=np.array([package(r) for r in train]); tedims=np.array([package(r) for r in test])
            mass=np.array([target(r,'mass_g') for r in train]); volumes=np.prod(trdims,axis=1)/1000
            # A single effective density through origin is the simple benchmark.
            uniform=LinearRegression(positive=True,fit_intercept=False).fit(volumes.reshape(-1,1),mass)
            Xtr,Xte=design(train,test)
            dimension_model=Ridge(alpha=1.0).fit(Xtr,np.log(trdims))
            pred_dims=np.exp(dimension_model.predict(Xte))
            pred_vol=np.prod(pred_dims,axis=1)/1000
            fold={'fold':fold_index,'effective_uniform_density':float(uniform.coef_[0]),'shell_scenarios':{}}
            shell_models={}
            for thickness in THICKNESSES:
                model=LinearRegression(positive=True,fit_intercept=False).fit(box_parts(trdims,thickness),mass)
                shell_models[thickness]=model
                fold['shell_scenarios'][str(thickness)]={'effective_interior_g_per_cm3':float(model.coef_[0]),
                                                        'effective_shell_g_per_cm3':float(model.coef_[1])}
            fitted.append(fold)
            for i,row in enumerate(test):
                part=row['part_number']; m=target(row,'mass_g'); vol=target(row,'body_volume_cm3')
                oldm=previous[(group_name,str(fold_index),part,'mass_g','curved_energy_voltage')]
                oldv=previous[(group_name,str(fold_index),part,'body_volume_cm3','curved_energy_voltage')]
                item={'evaluation':group_name,'fold':fold_index,'part_number':part,'series':row['series'],
                      'reference_mass_g':m,'reference_volume_cm3':vol,
                      'early_width_mm':float(pred_dims[i,0]),'early_height_mm':float(pred_dims[i,1]),
                      'early_length_mm':float(pred_dims[i,2]),'early_volume_cm3':float(pred_vol[i]),
                      'early_uniform_mass_g':float(uniform.predict([[pred_vol[i]]])[0]),
                      'diagnostic_known_volume_uniform_mass_g':float(uniform.predict([[vol]])[0]),
                      'earlier_curved_mass_g':float(oldm['prediction']),'earlier_curved_volume_cm3':float(oldv['prediction']),
                      'earlier_power_mass_g':float(oldm['power_law_prediction']),'earlier_power_volume_cm3':float(oldv['power_law_prediction'])}
                for t,model in shell_models.items():
                    code=str(t).replace('.','_')
                    item['early_shell_'+code+'_mass_g']=float(model.predict(box_parts(pred_dims[i:i+1],t))[0])
                    item['diagnostic_known_dimensions_shell_'+code+'_mass_g']=float(model.predict(box_parts(tedims[i:i+1],t))[0])
                predictions.append(item)
        subset=[x for x in predictions if x['evaluation']==group_name]
        assert len(subset)==334
        mass=np.array([x['reference_mass_g'] for x in subset]); volume=np.array([x['reference_volume_cm3'] for x in subset])
        def measure(y,k):return metrics(y,np.array([x[k] for x in subset]))
        names=['earlier_power_mass_g','earlier_curved_mass_g','early_uniform_mass_g',
               'early_shell_0_5_mass_g','early_shell_1_0_mass_g',
               'diagnostic_known_volume_uniform_mass_g','diagnostic_known_dimensions_shell_0_5_mass_g',
               'diagnostic_known_dimensions_shell_1_0_mass_g']
        result['grouping'][group_name]={'mass_g':{key:measure(mass,key) for key in names},
           'body_volume_cm3':{key:measure(volume,key) for key in ['earlier_power_volume_cm3','earlier_curved_volume_cm3','early_volume_cm3']},
           'fitted_coefficients':fitted}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'shell_sensitivity.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    with (OUT/'shell_sensitivity_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=predictions[0].keys());writer.writeheader();writer.writerows(predictions)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
