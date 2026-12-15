"""Step 1 of the final round: density as a weak power function of C and U, plus MPE and bootstrap CIs.

v1 density:  rho = rho_level                         (level = manufacturer+group, else manufacturer, else all)
v2 density:  rho = rho_level * (C/10 uF)^b * (U/800 V)^a   with b, a shared by all families
(the form used by Brooks et al. for weighed film capacitors, D = k V^alpha C^beta).

Acceptance rule, fixed BEFORE running (also written to the output JSON):
  A1  scenario 'new family of a known group' (leave-one-family-out): the median over families of the
      mass MPE improves by at least 1.5 percentage points,
  A2  no family's mass MPE in that scenario gets worse by more than 2 percentage points,
  A3  both fitted exponents are negative and smaller than 0.1 in magnitude.
Volume is untouched by this change. If any rule fails, v1 stays.

Bootstrap: 200 cluster resamples (packages resampled with replacement inside each family), refitting
the shared volume law, group factors and densities, gives 95 % intervals for every coefficient.

Run: python exploration/density_refinement.py   (after family_generalization.py)
"""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from family_generalization import (load_all, cols, family_weights, fit_generic, fit_grouped, densities,
                                   lookup_density, vol_pred, package_folds, FAMILIES)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'Results' / 'exploration'
C0, U0 = 10.0, 800.0
RULE = {'A1_min_improvement_pts': 1.5, 'A2_max_family_worsening_pts': 2.0, 'A3_max_abs_exponent': 0.1}
N_BOOT = 200


def level_keys(r):
    return {'manufacturer_group': f"{r['manufacturer']} / {r['group']}", 'manufacturer': r['manufacturer'], 'all': 'all'}


def fit_density_power(rows):
    """Weighted LS on log(m / V_ref) = log rho_key + b ln(C/C0) + a ln(U/U0), one fit per level.
    Returns {level: {'intercepts': {key: rho}, 'b': .., 'a': ..}}."""
    C, U, V, M = cols(rows); w = family_weights(rows)
    y = np.log(M / V); lc = np.log(C / C0); lu = np.log(U / U0)
    out = {}
    for level in ('manufacturer_group', 'manufacturer', 'all'):
        keys = [level_keys(r)[level] for r in rows]; uniq = sorted(set(keys))
        X = np.column_stack([np.array([k == u for k in keys], float) for u in uniq] + [lc, lu])
        sw = np.sqrt(w)
        coef = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
        out[level] = {'intercepts': {u: float(np.exp(c)) for u, c in zip(uniq, coef[:len(uniq)])},
                      'b_C': float(coef[-2]), 'a_U': float(coef[-1])}
    return out


def power_density(model, r):
    for level in ('manufacturer_group', 'manufacturer', 'all'):
        key = level_keys(r)[level]
        if key in model[level]['intercepts']:
            m = model[level]
            return m['intercepts'][key] * (r['C'] / C0) ** m['b_C'] * (r['U'] / U0) ** m['a_U'], level
    raise KeyError


def fam_metrics(rows, pred, target):
    out = defaultdict(list)
    for r, p in zip(rows, pred):
        out[r['family']].append(abs(p / r[target] - 1) * 100)
    return {f: {'mpe': float(np.mean(v)), 'median_ape': float(np.median(v)), 'p90_ape': float(np.percentile(v, 90)), 'n': len(v)}
            for f, v in out.items()}


def scenarios(rows):
    """Mass predictions for v1 and v2 density in three scenarios. Volume model identical in both."""
    n = len(rows); res = {}
    fams = sorted({r['family'] for r in rows})
    # A: new family of a known group (leave-one-family-out)
    A = {'v1': np.full(n, np.nan), 'v2': np.full(n, np.nan), 'vol': np.full(n, np.nan)}
    for f in fams:
        te = [i for i, r in enumerate(rows) if r['family'] == f]
        train = [r for r in rows if r['family'] != f]
        if FAMILIES[f][1] not in {r['group'] for r in train}:
            continue
        p = fit_grouped(train); d1 = densities(train); d2 = fit_density_power(train)
        for i in te:
            r = rows[i]
            v = p['volume_factor'][r['group']] * vol_pred(np.array([r['C']]), np.array([r['U']]), p)[0]
            A['vol'][i] = v; A['v1'][i] = lookup_density(d1, r)[0] * v; A['v2'][i] = power_density(d2, r)[0] * v
    # B: known family, unseen packages
    B = {'v1': np.zeros(n), 'v2': np.zeros(n), 'vol': np.zeros(n)}
    # K: known volume (reference box), known family, unseen packages: isolates the density model
    K = {'v1': np.zeros(n), 'v2': np.zeros(n)}
    for te in package_folds(rows, n_folds=10):
        train = [rows[i] for i in np.setdiff1d(np.arange(n), te)]
        p = fit_grouped(train); d1 = densities(train); d2 = fit_density_power(train)
        for i in te:
            r = rows[i]
            v = p['volume_factor'][r['group']] * vol_pred(np.array([r['C']]), np.array([r['U']]), p)[0]
            r1 = lookup_density(d1, r)[0]; r2 = power_density(d2, r)[0]
            B['vol'][i] = v; B['v1'][i] = r1 * v; B['v2'][i] = r2 * v
            K['v1'][i] = r1 * r['V']; K['v2'][i] = r2 * r['V']
    okA = np.isfinite(A['v1'])
    rA = [r for r, o in zip(rows, okA) if o]
    res['A_new_family_known_group'] = {'v1': fam_metrics(rA, A['v1'][okA], 'mass'), 'v2': fam_metrics(rA, A['v2'][okA], 'mass'),
                                       'volume': fam_metrics(rA, A['vol'][okA], 'V')}
    res['B_known_family'] = {'v1': fam_metrics(rows, B['v1'], 'mass'), 'v2': fam_metrics(rows, B['v2'], 'mass'),
                             'volume': fam_metrics(rows, B['vol'], 'V')}
    res['K_known_volume_known_family'] = {'v1': fam_metrics(rows, K['v1'], 'mass'), 'v2': fam_metrics(rows, K['v2'], 'mass')}
    for s in res.values():
        s['median_over_families'] = {k: {m: float(np.median([x[m] for x in s[k].values()])) for m in ('mpe', 'median_ape', 'p90_ape')}
                                     for k in s if k in ('v1', 'v2', 'volume')}
    return res


def bootstrap(rows, n_boot=N_BOOT, seed=1):
    rng = np.random.default_rng(seed)
    boxes = defaultdict(list)
    for i, r in enumerate(rows):
        boxes[(r['family'], r['W'], r['H'], r['L'])].append(i)
    by_fam = defaultdict(list)
    for k, idx in boxes.items():
        by_fam[k[0]].append(idx)
    draws = defaultdict(list)
    for _ in range(n_boot):
        sample = []
        for f, groups in by_fam.items():
            for j in rng.integers(0, len(groups), len(groups)):
                sample.extend(groups[j])
        rs = [rows[i] for i in sample]
        p = fit_grouped(rs); d = fit_density_power(rs); d1 = densities(rs)
        draws['v_star_V'].append(p['v_star_V']); draws['alpha'].append(p['alpha']); draws['beta_mm'].append(p['beta_mm'])
        for g, k in p['volume_factor'].items():
            draws[f'k_{g}'].append(k)
        for key, rho in d1['manufacturer_group'].items():
            draws[f'rho_v1 {key}'].append(rho)
        draws['density_exponent_b_C'].append(d['manufacturer_group']['b_C'])
        draws['density_exponent_a_U'].append(d['manufacturer_group']['a_U'])
    return {k: {'p2.5': float(np.percentile(v, 2.5)), 'median': float(np.median(v)), 'p97.5': float(np.percentile(v, 97.5))}
            for k, v in draws.items()}


def main():
    rows = load_all()
    full = fit_density_power(rows)
    res = {'rule_fixed_before_running': RULE, 'reference_C_uF': C0, 'reference_U_V': U0,
           'v2_density_model_all_data': full, 'scenarios': scenarios(rows)}
    A = res['scenarios']['A_new_family_known_group']
    d_med = A['median_over_families']['v1']['mpe'] - A['median_over_families']['v2']['mpe']
    worst = max(A['v2'][f]['mpe'] - A['v1'][f]['mpe'] for f in A['v1'])
    b, a = full['manufacturer_group']['b_C'], full['manufacturer_group']['a_U']
    checks = {'A1_improvement_pts': d_med, 'A1_pass': d_med >= RULE['A1_min_improvement_pts'],
              'A2_worst_family_change_pts': worst, 'A2_pass': worst <= RULE['A2_max_family_worsening_pts'],
              'A3_exponents': [b, a], 'A3_pass': (b < 0 and a < 0 and max(abs(b), abs(a)) < RULE['A3_max_abs_exponent'])}
    checks['adopt_v2'] = bool(checks['A1_pass'] and checks['A2_pass'] and checks['A3_pass'])
    res['decision'] = checks
    res['bootstrap_95pct'] = bootstrap(rows)
    (OUT / 'density_refinement.json').write_text(json.dumps(res, indent=2))
    print(json.dumps(checks, indent=1))
    for s, v in res['scenarios'].items():
        print(s, {k: {m: round(x, 1) for m, x in vv.items()} for k, vv in v['median_over_families'].items()})


if __name__ == '__main__':
    main()
