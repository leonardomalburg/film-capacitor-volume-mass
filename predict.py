"""Early-design estimate of body volume and mass of a boxed MKP DC-link film capacitor.

Inputs a designer has before choosing a part: capacitance C (uF), rated DC voltage U at 85 degC (V),
a macro group (G1..G5) and, optionally, the manufacturer.

The model is a closed-form, physics-informed equation:

    x      = [ C_uF * ((V_star + U) / 1000)^2 ]^(1/3)        dielectric-volume length scale
    V_box  = k_g * ( (alpha * x + beta) / 10 )^3              body volume, cm3
    m      = rho * V_box                                       mass, g

    V_star = 268.4 V, alpha = 10.97 mm/(uF^1/3 kV^2/3), beta = 4.50 mm (shared by all families)
    k_g    : macro-group volume factor (G1 = 1)
    rho    : density for (manufacturer, group), else manufacturer, else all data

Coefficients are fitted by family_generalization.py on 886 Vishay and TDK parts (377 + 509 unique, 9 families;
six Vishay parts with doubtful catalog masses excluded, see Working data/data_quality_flags.csv),
each family weighted equally. Error bands are the cross-validated errors of that study.
Masses are catalog values (Vishay) or chart values with about +/-30 % (TDK). Volume is the
external box W x H x L, leads excluded.

Zero-shot check on two manufacturers never used in fitting (WIMA DC-LINK MKP 4, KEMET C4AQ, 438 parts):
volume median error 13.6 %, 90th percentile 30.7 % (third_manufacturer_test.py).
Group choice: G2's factor comes mainly from humidity-robust (THB) designs. Automotive qualification alone
(Vishay MKP1848, KEMET C4AQ) fitted G1 better. This was observed after the fact and is not yet tested on new data.

Usage:
    python predict.py 60 800 --group G1 --manufacturer Vishay
    python predict.py --demo          # worked examples against catalog parts
    python predict.py --check         # built-in coefficients vs Results/family_generalization.json
"""
import argparse
import json
from pathlib import Path

V_STAR = 268.44        # V
ALPHA = 10.9696        # mm per (uF^1/3 kV^2/3)
BETA = 4.5019          # mm
GROUPS = {
    'G1': (1.000, 'Standard industrial DC-link (85 degC rated, compact)'),
    'G2': (1.215, 'Ruggedized DC-link (AEC-Q200 / humidity THB)'),
    'G3': (1.070, 'Low-profile / slim DC-link'),
    'G4': (1.495, 'High-temperature automotive DC-link (105-125 degC)'),
    'G5': (2.498, 'Older-generation DC-link'),
}
DENSITY = {   # g/cm3, mass / box volume
    ('Vishay', 'G1'): 1.055, ('Vishay', 'G2'): 1.063, ('Vishay', 'G3'): 0.793,
    ('TDK', 'G1'): 1.164, ('TDK', 'G2'): 1.225, ('TDK', 'G3'): 1.028, ('TDK', 'G4'): 1.196, ('TDK', 'G5'): 1.179,
    ('Vishay', None): 0.934, ('TDK', None): 1.151, (None, None): 1.058,
}
# Absolute percentage error of the cross-validated study (median, 90th percentile), per density source.
BANDS = {
    'manufacturer+group': {'volume': (10.5, 22.6), 'mass': (10.2, 23.7)},
    'manufacturer only': {'volume': (11.8, 29.4), 'mass': (17.7, 39.1)},
    'all data (unverified)': {'volume': (11.8, 29.4), 'mass': (None, None)},
}
RANGE = {   # (C min, C max, U min, U max) in the data per group
    'G1': (1.0, 480, 450, 1200), 'G2': (0.33, 120, 450, 1600), 'G3': (2.0, 100, 450, 1100),
    'G4': (1.0, 50, 630, 840), 'G5': (0.47, 270, 300, 875),
}


def predict(C_uF, U_V, group='G1', manufacturer=None):
    """Return a dict with predicted volume (cm3), mass (g), density used and error bands."""
    group = group.upper()
    if group not in GROUPS:
        raise ValueError(f'group must be one of {list(GROUPS)}')
    if C_uF <= 0 or U_V <= 0:
        raise ValueError('C and U must be positive')
    k, desc = GROUPS[group]
    x = (C_uF * ((V_STAR + U_V) / 1000.0) ** 2) ** (1 / 3)
    volume = k * ((ALPHA * x + BETA) / 10.0) ** 3
    if (manufacturer, group) in DENSITY:
        rho, source = DENSITY[(manufacturer, group)], 'manufacturer+group'
    elif manufacturer is not None and (manufacturer, None) in DENSITY:
        rho, source = DENSITY[(manufacturer, None)], 'manufacturer only'
    else:
        rho, source = DENSITY[(None, None)], 'all data (unverified)'
    cmin, cmax, umin, umax = RANGE[group]
    warnings = []
    if not (cmin <= C_uF <= cmax and umin <= U_V <= umax):
        warnings.append(f'outside the data range of {group}: C {cmin}-{cmax} uF, U {umin}-{umax} V (extrapolation)')
    if source != 'manufacturer+group':
        warnings.append(f'density from {source}, so mass is less certain')
    band = BANDS[source]
    return {'volume_cm3': volume, 'mass_g': rho * volume, 'density_g_cm3': rho, 'density_source': source,
            'group': f'{group}: {desc}', 'volume_error_pct_median_p90': band['volume'],
            'mass_error_pct_median_p90': band['mass'], 'warnings': warnings}


def _fmt(r):
    vm, vp = r['volume_error_pct_median_p90']; mm, mp = r['mass_error_pct_median_p90']
    mass_band = f'typically +/-{mm:.0f} %, 90 % of parts within +/-{mp:.0f} %' if mm else 'error not validated'
    lines = [f"  volume  {r['volume_cm3']:8.1f} cm3   (typically +/-{vm:.0f} %, 90 % of parts within +/-{vp:.0f} %)",
             f"  mass    {r['mass_g']:8.1f} g     ({mass_band})",
             f"  density {r['density_g_cm3']:.3f} g/cm3 from {r['density_source']}, group {r['group']}"]
    lines += [f'  ! {w}' for w in r['warnings']]
    return '\n'.join(lines)


def demo():
    """A few catalog parts the reader can look up, each predicted from C, U, group and manufacturer only."""
    cases = [  # part, C, U (85 degC), group, manufacturer, catalog box volume cm3, catalog mass g
        ('Vishay MKP1848C61080JP*  (18.5x35.5x43 mm)', 10, 800, 'G1', 'Vishay', 28.24, 34.0),
        ('Vishay MKP1848C71250JY5  (45x45x57.5 mm)', 120, 500, 'G1', 'Vishay', 116.44, 150.0),
        ('Vishay MKP1848S62010JY*F (39x24x57.5 mm)', 20, 1000, 'G3', 'Vishay', 53.82, 39.0),
        ('TDK B32776Z9226K000      (X/Y/Z, chart mass)', 22, 900, 'G1', 'TDK', 49.98, 60.0),
        ('TDK B32778P8276+000      (P, chart mass)', 27, 840, 'G4', 'TDK', 100.625, 120.0),
    ]
    print('Worked examples (prediction from C, U, group and manufacturer only):\n')
    for name, C, U, g, m, v_ref, m_ref in cases:
        r = predict(C, U, g, m)
        ref = '' if v_ref is None else f'   catalog: {v_ref:.1f} cm3, {m_ref:.1f} g'
        print(f'{name}: {C} uF, {U} V, {g}, {m}{ref}\n{_fmt(r)}\n')
    print('Same 50 uF / 800 V requirement in each macro group (manufacturer TDK):')
    for g in GROUPS:
        r = predict(50, 800, g, 'TDK')
        print(f"  {g}: {r['volume_cm3']:6.1f} cm3  {r['mass_g']:6.1f} g   {GROUPS[g][1]}")


def check():
    path = Path(__file__).resolve().parent / 'Results' / 'family_generalization.json'
    fc = json.loads(path.read_text())['group_correction']['final_coefficients']
    law = fc['shared_volume_law']
    worst = max(abs(V_STAR / law['v_star_V'] - 1), abs(ALPHA / law['alpha'] - 1), abs(BETA / law['beta_mm'] - 1),
                *[abs(GROUPS[g][0] / v['factor'] - 1) for g, v in fc['macro_group_volume_factor'].items()])
    print(f'largest relative difference to fitted coefficients: {worst * 100:.2f} %')
    return worst < 0.005


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('C_uF', nargs='?', type=float); ap.add_argument('U_V', nargs='?', type=float)
    ap.add_argument('--group', default='G1'); ap.add_argument('--manufacturer', default=None)
    ap.add_argument('--demo', action='store_true'); ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    if a.check:
        raise SystemExit(0 if check() else 1)
    if a.demo or a.C_uF is None:
        demo()
    else:
        print(f'{a.C_uF:g} uF, {a.U_V:g} V DC (85 degC)\n' + _fmt(predict(a.C_uF, a.U_V, a.group, a.manufacturer)))
