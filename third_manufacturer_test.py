"""Zero-shot test of the frozen v1 equation on two manufacturers never used in development.

Data: Working data/third_manufacturer_dimensions.csv (WIMA DC-LINK MKP 4 and KEMET C4AQ), extracted from the
datasheets. Neither catalog lists masses, so this is a VOLUME test. Voltage input is the 85 degC rating.

Protocol, fixed BEFORE running (also written to the output JSON):
  - model: the v1 coefficients exactly as in predict.py; nothing is refitted on these parts
  - macro group from datasheet wording only, applying the existing group definitions literally:
      WIMA DC-LINK MKP 4 (industrial DC-link, max 105 degC; AEC-Q200 listed as a feature) -> G1
      KEMET C4AQ box case ('for DC Link (Automotive Grade)', max 125 degC)              -> G2
      KEMET C4AQ case letter L ('Low Profile box plastic case')                           -> G3
    sensitivity (reported, not primary): WIMA -> G2, KEMET box -> G4, KEMET low profile -> G2
  - exact duplicates (same manufacturer, C, U, W, H, L) are merged
  - reference models on the same parts: no-group generic law and a power law, both fitted on all 886
    development parts (C, U only)
  - verdict against the band predict.py states for G1-G3 with a manufacturer+group density:
      volume median abs. error 10.5 %, 90th percentile 22.6 %. 'Consistent' if the observed median is
      at most 1.5 x 10.5 % and the 90th percentile at most 1.5 x 22.6 %.
Run: python third_manufacturer_test.py   (after family_generalization.py)
"""
import json
from pathlib import Path
import numpy as np
from common import load_csv
from predict import V_STAR, ALPHA, BETA, GROUPS
from family_generalization import load_all, fit_generic, vol_pred, cols

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'Results'
PRIMARY = {('WIMA', 'box'): 'G1', ('KEMET', 'box'): 'G2', ('KEMET', 'low profile'): 'G3'}
SENSITIVITY = {('WIMA', 'box'): 'G2', ('KEMET', 'box'): 'G4', ('KEMET', 'low profile'): 'G2'}
BAND = {'median': 10.5, 'p90': 22.6, 'factor': 1.5}


def v1_volume(C, U, group):
    x = (C * ((V_STAR + U) / 1000.0) ** 2) ** (1 / 3)
    return GROUPS[group][0] * ((ALPHA * x + BETA) / 10.0) ** 3


def stats(ref, pred):
    r = pred / ref - 1; a = np.abs(r) * 100
    return {'n': int(len(ref)), 'median_ape_pct': float(np.median(a)), 'p90_ape_pct': float(np.percentile(a, 90)),
            'mpe_pct': float(np.mean(a)), 'median_signed_pct': float(np.median(r) * 100),
            'within_25pct_share': float(np.mean(a <= 25) * 100)}


def main():
    raw = load_csv(ROOT / 'Working data' / 'third_manufacturer_dimensions.csv')
    seen, rows = set(), []
    for r in raw:
        key = (r['manufacturer'], r['capacitance_uF'], r['rated_voltage_85C_V'], r['width_mm'], r['height_mm'], r['length_mm'])
        if key not in seen:
            seen.add(key); rows.append(r)
    C = np.array([float(r['capacitance_uF']) for r in rows]); U = np.array([float(r['rated_voltage_85C_V']) for r in rows])
    V = np.array([float(r['width_mm']) * float(r['height_mm']) * float(r['length_mm']) / 1000 for r in rows])
    sets = sorted({(r['manufacturer'], r['case_type']) for r in rows})

    dev = load_all()
    gen = fit_generic(dev)
    Cd, Ud, Vd, _ = cols(dev)
    A = np.column_stack((np.ones_like(Cd), np.log(Cd), np.log(Ud)))
    pw = np.linalg.lstsq(A, np.log(Vd), rcond=None)[0]
    dev_range = {'C_uF': [float(Cd.min()), float(Cd.max())], 'U_V': [float(Ud.min()), float(Ud.max())]}

    res = {'protocol_fixed_before_running': {'primary_groups': {f'{m} {c}': g for (m, c), g in PRIMARY.items()},
                                             'sensitivity_groups': {f'{m} {c}': g for (m, c), g in SENSITIVITY.items()},
                                             'band': BAND},
           'rows_after_dedup': len(rows), 'development_input_range': dev_range, 'sets': {}}
    records = []
    for s in sets + [('ALL', 'primary')]:
        idx = np.array([True] * len(rows)) if s[0] == 'ALL' else np.array([(r['manufacturer'], r['case_type']) == s for r in rows])
        keys = [(r['manufacturer'], r['case_type']) for r, k in zip(rows, idx) if k]
        p1 = np.array([v1_volume(c, u, PRIMARY[k]) for c, u, k in zip(C[idx], U[idx], keys)])
        p2 = np.array([v1_volume(c, u, SENSITIVITY[k]) for c, u, k in zip(C[idx], U[idx], keys)])
        pg = vol_pred(C[idx], U[idx], gen)
        pp = np.exp(pw[0] + pw[1] * np.log(C[idx]) + pw[2] * np.log(U[idx]))
        out = int(np.sum((C[idx] < dev_range['C_uF'][0]) | (C[idx] > dev_range['C_uF'][1]) |
                         (U[idx] < dev_range['U_V'][0]) | (U[idx] > dev_range['U_V'][1])))
        name = ' '.join(s)
        prim = stats(V[idx], p1)
        res['sets'][name] = {'rows': int(idx.sum()), 'outside_dev_range': out,
                             'v1_primary_group': prim, 'v1_sensitivity_group': stats(V[idx], p2),
                             'generic_no_group': stats(V[idx], pg), 'power_law_C_U': stats(V[idx], pp),
                             'consistent_with_stated_band': bool(prim['median_ape_pct'] <= BAND['factor'] * BAND['median'] and
                                                                 prim['p90_ape_pct'] <= BAND['factor'] * BAND['p90'])}
        if s[0] != 'ALL':
            for r, c, u, v, a, b, g in zip([r for r, k in zip(rows, idx) if k], C[idx], U[idx], V[idx], p1, p2, pg):
                records.append([r['manufacturer'], r['series'], r['case_type'], r['part_number'], c, u, round(v, 3),
                                PRIMARY[(r['manufacturer'], r['case_type'])], round(a, 3), round(100 * (a / v - 1), 1),
                                SENSITIVITY[(r['manufacturer'], r['case_type'])], round(b, 3), round(g, 3)])
    import csv
    with (OUT / 'third_manufacturer_predictions.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['manufacturer', 'series', 'case_type', 'part_number', 'C_uF', 'U85_V', 'ref_volume_cm3', 'primary_group',
                    'pred_volume_primary', 'error_primary_pct', 'sensitivity_group', 'pred_volume_sensitivity', 'pred_volume_generic'])
        w.writerows(records)
    (OUT / 'third_manufacturer_test.json').write_text(json.dumps(res, indent=2))
    for k, v in res['sets'].items():
        p = v['v1_primary_group']; s2 = v['v1_sensitivity_group']; g = v['generic_no_group']; q = v['power_law_C_U']
        print(f"{k:22s} n={v['rows']:3d}  primary med {p['median_ape_pct']:5.1f}% p90 {p['p90_ape_pct']:5.1f}% bias {p['median_signed_pct']:+5.1f}%"
              f" | sens med {s2['median_ape_pct']:5.1f}% | generic {g['median_ape_pct']:5.1f}% | power {q['median_ape_pct']:5.1f}%"
              f" | consistent={v['consistent_with_stated_band']} outside={v['outside_dev_range']}")


if __name__ == '__main__':
    main()
