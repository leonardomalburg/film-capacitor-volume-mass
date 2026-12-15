"""Explore simple early-design baselines using the checked capacitor records.

The slim-line Vishay series and all TDK records remain reserved for later tests.
Run from any directory with Python and NumPy: python baseline_exploration.py
"""
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'Working data'
OUTPUT = ROOT / 'Results' / 'exploration'


def load_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def number(row, field):
    value = float(row[field])
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid {field} for {row.get('part_number', '')}")
    return value


def scores(y, prediction):
    absolute = np.abs(prediction - y)
    return {'mae': float(np.mean(absolute)),
            'median_absolute_percentage_error': float(np.median(absolute / y) * 100)}


def main():
    all_rows = load_csv(DATA / 'film_capacitors_working.csv')
    candidates = load_csv(DATA / 'tdk_dc_link_complete_candidates.csv')
    audit = load_csv(DATA / 'tdk_electrical_source_audit.csv')
    audit_by_part = {r['part_number_pattern']: r for r in audit}
    if len(audit_by_part) != len(audit):
        raise ValueError('Duplicate part numbers in TDK audit')
    checked_tdk = [r for r in candidates if audit_by_part[r['part_number_pattern']]['electrical_table_status'] == 'matched']
    vishay = [r for r in all_rows if r['manufacturer'].startswith('Vishay') and r['mass_g']]
    if (len(vishay), len(checked_tdk)) != (383, 775):
        raise ValueError('Data counts changed. Review sources before continuing.')
    if len({r['part_number'] for r in vishay}) != len(vishay):
        raise ValueError('Duplicate Vishay ordering-code patterns')
    if len({r['part_number_pattern'] for r in checked_tdk}) != len(checked_tdk):
        raise ValueError('Duplicate checked TDK ordering-code patterns')
    development = [r for r in vishay if r['series'] in ('MKP1848C', 'MKP1848')]
    reserved_vishay = [r for r in vishay if r['series'] == 'MKP1848S']
    if len(development) != 334 or len(reserved_vishay) != 49:
        raise ValueError('Unexpected Vishay series counts')
    for r in development:
        for field in ('capacitance_uF','rated_voltage_V','width_mm','height_mm','length_mm','mass_g'):
            number(r, field)
    
    def package(r):
        return tuple(number(r, k) for k in ('width_mm','height_mm','length_mm'))
    def inputs(r):
        return (number(r,'capacitance_uF'), number(r,'rated_voltage_V'))
    def target(r, name):
        return number(r,'mass_g') if name == 'mass_g' else np.prod(package(r)) / 1000
    folds = []
    for held_out in ('MKP1848C','MKP1848'):
        train = [r for r in development if r['series'] != held_out]
        test = [r for r in development if r['series'] == held_out]
        train_inputs = {inputs(r) for r in train}
        train_packages = {package(r) for r in train}
        X_train = np.asarray([inputs(r) for r in train])
        X_test = np.asarray([inputs(r) for r in test])
        # An intercept and log-transformed electrical inputs give an interpretable
        # power law: target = a * capacitance**b * voltage**c.
        X_train = np.column_stack((np.ones(len(train)), np.log(X_train)))
        X_test = np.column_stack((np.ones(len(test)), np.log(X_test)))
        fold = {'held_out_series': held_out, 'train_rows': len(train), 'test_rows': len(test),
                'test_rows_with_seen_input_pair': sum(inputs(r) in train_inputs for r in test),
                'test_rows_with_seen_package': sum(package(r) in train_packages for r in test),
                'targets': {}}
        for name in ('mass_g','body_volume_cm3'):
            y_train = np.asarray([target(r,name) for r in train])
            y_test = np.asarray([target(r,name) for r in test])
            median = np.full(len(test), np.median(y_train))
            coef = np.linalg.lstsq(X_train, np.log(y_train), rcond=None)[0]
            prediction = np.exp(X_test @ coef)
            fold['targets'][name] = {'median_baseline': scores(y_test,median),
                                      'power_law_regression': scores(y_test,prediction)}
        folds.append(fold)
    report = {'purpose':'Exploratory leave-one-series-out comparisons within Vishay development data',
              'inputs':['capacitance_uF','rated_voltage_V'],
              'targets':['mass_g','body_volume_cm3'],
              'reserved':{'vishay_MKP1848S_rows':len(reserved_vishay),'checked_TDK_rows':len(checked_tdk)},
              'development_rows':len(development),'folds':folds,
              'caveats':['Development comparison only; reserved sets were not evaluated.',
                         'Repeated specifications and packages may cross series.',
                         'Vishay source rows follow existing collection and user confirmations; full independent audit is pending.',
                         'TDK weights are approximate chart-based values and are reserved.']}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    destination = OUTPUT / 'exploratory_baselines.json'
    destination.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__ == '__main__':
    main()
