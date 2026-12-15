"""Compare model errors with datasheet tolerances.

Vishay MKP1848/C/S (doc 26015): dimensions are nominal. Max PCB envelope = nominal + d,
min product dimension = nominal - d (2-pin rules), per lead pitch:
  pitch <=27.5: +0.5 w, +0.1 h, +0.5 l | -0.5 w, -0.5 h, -1.0 l
  pitch 37.5 : +0.7 w, +0.5 h, +0.7 l  | -1.0 w, -1.0 h, -1.0 l
  pitch 52.5 : +1.0 w, +0.5 h, +1.0 l  | -1.0 w, -1.0 h, -1.5 l
Vishay gives no mass tolerance. TDK: dimensions are maxima (no minus tolerance stated),
chart weights 'deviations up to approximately +/-30 %'.
Run after physics_informed_model.py and exploration/energy_refinement.py: python exploration/tolerance_check.py
"""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import load_csv, excluded_parts

ROOT = Path(__file__).resolve().parent.parent; RES = ROOT / 'Results'; OUT = RES / 'exploration'
PLUS = {27.5: (0.5, 0.1, 0.5), 37.5: (0.7, 0.5, 0.7), 52.5: (1.0, 0.5, 1.0)}
MINUS = {27.5: (0.5, 0.5, 1.0), 37.5: (1.0, 1.0, 1.0), 52.5: (1.0, 1.0, 1.5)}


def band(r):
    w, h, l = (float(r[k]) for k in ('width_mm', 'height_mm', 'length_mm'))
    p = float(r['lead_spacing_mm']); a, b, c = PLUS[p]; d, e, f = MINUS[p]
    v = w * h * l / 1000
    return v, (w - d) * (h - e) * (l - f) / 1000, (w + a) * (h + b) * (l + c) / 1000


def share(pred, lo, hi):
    return float(np.mean((pred >= lo) & (pred <= hi)) * 100)


def main():
    master = {r['part_number']: r for r in load_csv(ROOT / 'Working data' / 'film_capacitors_working.csv')}
    dev = [r for r in load_csv(RES / 'physics_model_dev_predictions.csv') if r['grouping'] == 'electrical_specifications']
    curved = {(r['part_number'], r['target']): float(r['prediction']) for r in load_csv(OUT / 'energy_refinement_predictions.csv')
              if r['grouping'] == 'electrical_specifications' and r['model'] == 'curved_energy_voltage'}
    held = load_csv(RES / 'physics_model_heldout_predictions.csv')
    res = {}

    def vishay(rows, name, with_curved):
        V = np.array([band(master[r['part_number'] if 'part_number' in r else r['part']]) for r in rows])
        M = np.array([float(r['ref_mass_g']) for r in rows])
        models = {'power_law': ('pred_volume_power', 'pred_mass_power'), 'physics': ('pred_volume_physics', 'pred_mass_physics')}
        out = {'rows': len(rows),
               'volume_tolerance_band_pct': {'median_minus': float(np.median(1 - V[:, 1] / V[:, 0]) * 100),
                                             'median_plus': float(np.median(V[:, 2] / V[:, 0] - 1) * 100),
                                             'smallest_box_minus_plus': [float((1 - V[:, 1] / V[:, 0]).max() * 100), float((V[:, 2] / V[:, 0] - 1).max() * 100)],
                                             'largest_box_minus_plus': [float((1 - V[:, 1] / V[:, 0]).min() * 100), float((V[:, 2] / V[:, 0] - 1).min() * 100)]},
               'models': {}}
        preds = {k: (np.array([float(r[a]) for r in rows]), np.array([float(r[b]) for r in rows])) for k, (a, b) in models.items()}
        if not with_curved:
            preds['physics_family_density'] = (preds['physics'][0], np.array([float(r['pred_mass_family_calibrated']) for r in rows]))
        if with_curved:
            preds['curved_energy'] = (np.array([curved[(r['part_number'], 'body_volume_cm3')] for r in rows]),
                                      np.array([curved[(r['part_number'], 'mass_g')] for r in rows]))
        for k, (pv, pm) in preds.items():
            rel_m = np.abs(pm / M - 1) * 100
            out['models'][k] = {'volume_within_datasheet_dimension_tolerance_pct_of_parts': share(pv, V[:, 1], V[:, 2]),
                                'mass_within_10pct': float(np.mean(rel_m <= 10) * 100),
                                'mass_within_20pct': float(np.mean(rel_m <= 20) * 100),
                                'mass_within_30pct': float(np.mean(rel_m <= 30) * 100)}
        res[name] = out

    vishay(dev, 'Vishay MKP1848/C dev, out-of-fold (unseen specs)', True)
    vishay([r for r in held if r['set'].startswith('Vishay')], 'Vishay MKP1848S held out', False)

    tdk = [r for r in held if r['set'].startswith('TDK') and 'B3267' not in r['series']]
    V = np.array([float(r['ref_volume_cm3']) for r in tdk]); M = np.array([float(r['ref_mass_g']) for r in tdk])
    t = {'rows': len(tdk), 'models': {}}
    for k, a, b in [('power_law', 'pred_volume_power', 'pred_mass_power'), ('physics', 'pred_volume_physics', 'pred_mass_physics'),
                    ('physics_family_density', 'pred_volume_physics', 'pred_mass_family_calibrated')]:
        pv = np.array([float(r[a]) for r in tdk]); pm = np.array([float(r[b]) for r in tdk])
        t['models'][k] = {'volume_at_or_below_max_box_pct': float(np.mean(pv <= V) * 100),
                          'volume_within_10pct_of_max_box': float(np.mean(np.abs(pv / V - 1) <= 0.10) * 100),
                          'mass_within_chart_pm30pct': float(np.mean(np.abs(pm / M - 1) <= 0.30) * 100)}
    res['TDK B3277 families held out, unique rows, 85 degC (chart mass +/-30 %)'] = t

    # Empirical label scatter: same C, U and same box, or same box only, in dev data
    excluded = excluded_parts(ROOT)
    rows = [r for r in master.values() if r['series'] in ('MKP1848', 'MKP1848C') and r['mass_g'] and r['part_number'] not in excluded]
    groups = {}
    for r in rows:
        groups.setdefault((r['width_mm'], r['height_mm'], r['length_mm']), []).append(float(r['mass_g']))
    dev_rel = [abs(m / np.median(g) - 1) * 100 for g in groups.values() for m in g]
    res['empirical_same_box_mass_scatter_pct'] = {'median': float(np.median(dev_rel)), 'p90': float(np.percentile(dev_rel, 90))}
    (OUT / 'tolerance_check.json').write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
