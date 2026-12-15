"""Physics-informed volume and mass model for boxed MKP film capacitors.

Idea, in one line per stage:
  1. Dielectric volume of a film capacitor:  V_diel = C * d^2 / (eps0 * eps_r).
     The film thickness needed for a rating is modelled as affine in voltage,
     d = (V_star + U) / E_slope, so V_diel is proportional to C * (V_star + U)^2.
     V_star absorbs the minimum practical film thickness and fixed margins.
  2. Box = wound element + a constant-thickness overhead (case wall, potting,
     clearance, end spray). With an equivalent cube side L = V_box^(1/3):
        L_box = alpha * V_diel_proxy^(1/3) + beta      (alpha >= 0, beta >= 0)
     beta (mm) is the overhead length. Small parts are overhead-dominated.
  3. Mass = effective density * predicted box volume. A core/overhead
     two-density split is also fitted with literature bounds, to test whether
     the mass labels can identify it.

Only three volume parameters (V_star, alpha, beta) and one density are fitted.
No dimensions, masses or package identifiers are inputs at prediction time.

Part A uses the same grouped 5-fold development splits as the earlier scripts
(328 MKP1848 + MKP1848C rows; the six parts in data_quality_flags.csv are excluded). Part B freezes the model on all development
rows and evaluates it once on the reserved MKP1848S rows and on the 775
source-checked TDK candidates (TDK masses are approximate case-chart values).

Run from the project root:  python physics_informed_model.py
Needs only NumPy and matplotlib.
"""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import load_csv, inputs, package, grouped_folds, excluded_parts

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'Results'
OUT.mkdir(exist_ok=True)
EPS = 8.854e-12 * 2.2          # F/m, polypropylene relative permittivity ~2.2
V_STAR_GRID = np.geomspace(20, 20000, 400)
# Literature-motivated bounds for the two-density test (g/cm3):
# core = wound PP (0.905) + sprayed Zn/Sn contacts; overhead = filled epoxy
# (~1.4-1.9), glass-filled PBT case (~1.3-1.6), plus any air clearance.
CORE_BOUNDS = (0.85, 1.40)
OVER_BOUNDS = (0.60, 2.00)
# TDK B3277 D/E/G/J/T: VR at 70 degC -> Vop at 85 degC (from working dataset notes).
TDK_VOP85 = {450: 450, 575: 500, 800: 700, 900: 800, 1100: 920, 1300: 1100}


# ----------------------------------------------------------------- model
def proxy(C, U, v_star):
    """Cube root of C*(V_star+U)^2 in uF^(1/3) kV^(2/3): dielectric-volume length scale."""
    return (C * ((v_star + U) / 1000.0) ** 2) ** (1 / 3)


def fit_volume(C, U, vol):
    """Grid over V_star; nonnegative weighted LS for alpha, beta on the cube-root length."""
    L = 10 * vol ** (1 / 3)               # mm
    w = 1 / L                             # relative error in length
    best = None
    for v_star in V_STAR_GRID:
        x = proxy(C, U, v_star)
        A = np.column_stack((x, np.ones_like(x)))
        coef = np.linalg.lstsq(A * w[:, None], L * w, rcond=None)[0]
        if coef[1] < 0:                   # beta must be nonnegative
            coef = np.array([np.sum(x * L * w * w) / np.sum(x * x * w * w), 0.0])
        if coef[0] <= 0:
            continue
        sse = float(np.sum(((A @ coef - L) * w) ** 2))
        if best is None or sse < best['sse']:
            best = {'sse': sse, 'v_star_V': float(v_star), 'alpha': float(coef[0]), 'beta_mm': float(coef[1])}
    best['floor_cm3'] = float(vol.min())
    return best


def geometry(C, U, p, floor=False):
    """Predicted core and box volume (cm3). With floor=True the box is not allowed below the
    smallest case seen in training (minimum case set by lead pitch and manufacturing).
    The floor is an optional scenario that assumes the family's smallest case is known; it is off
    in the main model because it hurts when that smallest case is not in the training data."""
    x = proxy(C, U, p['v_star_V'])
    core = (p['alpha'] * x / 10) ** 3
    box = ((p['alpha'] * x + p['beta_mm']) / 10) ** 3
    if floor:
        box = np.maximum(box, p['floor_cm3'])
    return core, box


def fit_density(box, mass):
    """Single effective density, minimising relative squared error."""
    return float(np.sum(box / mass) / np.sum((box / mass) ** 2))


def fit_split(core, box, mass):
    """Two densities (core, overhead) with bounds; tiny active-set search, relative error."""
    A = np.column_stack((core, box - core))
    w = 1 / mass
    lo = np.array([CORE_BOUNDS[0], OVER_BOUNDS[0]]); hi = np.array([CORE_BOUNDS[1], OVER_BOUNDS[1]])
    free = np.linalg.lstsq(A * w[:, None], mass * w, rcond=None)[0]
    cands = [free] if np.all((free >= lo) & (free <= hi)) else []
    for i in range(2):
        j = 1 - i
        for val in (lo[i], hi[i]):
            r = mass - A[:, i] * val
            cj = np.clip(np.sum(A[:, j] * r * w * w) / np.sum(A[:, j] ** 2 * w * w), lo[j], hi[j])
            c = np.zeros(2); c[i] = val; c[j] = cj; cands.append(c)
    best = min(cands, key=lambda c: np.sum(((A @ c - mass) * w) ** 2))
    return {'core_density': float(best[0]), 'overhead_density': float(best[1]),
            'unconstrained': [float(v) for v in free]}


def fit_power(C, U, y):
    A = np.column_stack((np.ones_like(C), np.log(C), np.log(U)))
    return np.linalg.lstsq(A, np.log(y), rcond=None)[0]


def pred_power(coef, C, U):
    return np.exp(coef[0] + coef[1] * np.log(C) + coef[2] * np.log(U))


def implied_field(alpha):
    """Field slope E (V/um) that makes the core 100 % dielectric; a lower bound on E."""
    # core[cm3] = alpha^3 C_uF (V*+U)^2 1e-9 ; V_diel[cm3] = C_uF (V*+U)^2 / (eps E^2)
    return float(np.sqrt(1e9 / (EPS * alpha ** 3)) / 1e6)


# ----------------------------------------------------------------- helpers
def metrics(y, p):
    e = np.abs(p - y); r = e / y
    return {'n': int(len(y)), 'mae': float(e.mean()), 'median_ape_pct': float(np.median(r) * 100),
            'p90_ape_pct': float(np.percentile(r, 90) * 100), 'max_ape_pct': float(r.max() * 100),
            'median_signed_pct': float(np.median(p / y - 1) * 100)}


def arrays(rows, cap='capacitance_uF', volt='rated_voltage_V', mass='mass_g'):
    C = np.array([float(r[cap]) for r in rows]); U = np.array([float(r[volt]) for r in rows])
    V = np.array([float(r['width_mm']) * float(r['height_mm']) * float(r['length_mm']) / 1000 for r in rows])
    M = np.array([float(r[mass]) for r in rows])
    return C, U, V, M


def write_csv(path, header, records):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(records)


# ----------------------------------------------------------------- data quality
FLAGGED_BOX = ('130.0', '65.0', '57.5')   # six MKP1848C parts, 359-608 g in one nominal box


def quality_flags(all_rows):
    """Write the data-quality list. The six parts are EXCLUDED from every analysis (decision of
    15 Dec 2026: the manufacturer could not confirm the masses in time). Dimensions are not in doubt."""
    flags = []
    for r in all_rows:
        if (r['width_mm'], r['height_mm'], r['length_mm']) == FLAGGED_BOX and r['mass_g']:
            dens = float(r['mass_g']) / (130 * 65 * 57.5 / 1000)
            flags.append([r['part_number'], r['series'], 'mass', r['mass_g'], f'{dens:.2f}', 'exclude',
                          'Six parts in the same nominal 130x65x57.5 mm box list 359-608 g (0.74-1.25 g/cm3); '
                          'not explained by C or U; the 359 g and 393 g values are below every other MKP1848C package (>=0.83 g/cm3). '
                          'Excluded 15 Dec 2026 because Vishay (doc 26015) could not confirm in time.'])
    write_csv(ROOT / 'Working data' / 'data_quality_flags.csv',
              ['part_number', 'series', 'field', 'value', 'mass_over_box_g_cm3', 'action', 'reason'], flags)
    return {f[0] for f in flags}


# ----------------------------------------------------------------- part A
def development(rows):
    C, U, V, M = arrays(rows)
    n = len(rows)
    out = {}; records = []
    for gname, gfn in [('electrical_specifications', inputs), ('body_dimensions', package)]:
        folds, n_groups = grouped_folds(rows, gfn)
        keys = ('vol_phys', 'mass_phys', 'vol_floor', 'mass_floor', 'mass_split', 'vol_power', 'mass_power', 'core_frac')
        P = {k: np.zeros(n) for k in keys}
        params = []
        for k, te in enumerate(folds, 1):
            te = np.array(te); tr = np.setdiff1d(np.arange(n), te)
            assert not ({gfn(rows[i]) for i in tr} & {gfn(rows[i]) for i in te})
            p = fit_volume(C[tr], U[tr], V[tr])
            core_tr, box_tr = geometry(C[tr], U[tr], p)          # predicted geometry on training rows
            rho = fit_density(box_tr, M[tr])
            split = fit_split(core_tr, box_tr, M[tr])
            _, box_fl_tr = geometry(C[tr], U[tr], p, floor=True)
            rho_fl = fit_density(box_fl_tr, M[tr])
            core, box = geometry(C[te], U[te], p)
            _, box_fl = geometry(C[te], U[te], p, floor=True)
            P['vol_phys'][te] = box; P['mass_phys'][te] = rho * box
            P['vol_floor'][te] = box_fl; P['mass_floor'][te] = rho_fl * box_fl
            P['mass_split'][te] = split['core_density'] * core + split['overhead_density'] * (box - core)
            P['core_frac'][te] = np.minimum(core / box, 1)
            P['vol_power'][te] = pred_power(fit_power(C[tr], U[tr], V[tr]), C[te], U[te])
            P['mass_power'][te] = pred_power(fit_power(C[tr], U[tr], M[tr]), C[te], U[te])
            params.append({'fold': k, **{kk: p[kk] for kk in ('v_star_V', 'alpha', 'beta_mm', 'floor_cm3')},
                           'effective_density': rho, **split})
        res = {'groups': n_groups, 'fold_parameters': params,
               'volume': {'physics': metrics(V, P['vol_phys']), 'physics_with_min_case_floor': metrics(V, P['vol_floor']),
                          'power_law': metrics(V, P['vol_power'])},
               'mass': {'physics_density': metrics(M, P['mass_phys']), 'physics_with_min_case_floor': metrics(M, P['mass_floor']),
                        'physics_two_density': metrics(M, P['mass_split']), 'power_law': metrics(M, P['mass_power'])},
               }
        bins = {}
        for lo, hi in [(0, 15), (15, 30), (30, 60), (60, 120), (120, 1e9)]:
            s = (V >= lo) & (V < hi)
            bins[f'{lo}-{hi if hi < 1e9 else "inf"} cm3'] = {
                'rows': int(s.sum()),
                'mean_predicted_core_fraction': float(P['core_frac'][s].mean()),
                'mass_phys': metrics(M[s], P['mass_phys'][s]), 'mass_power': metrics(M[s], P['mass_power'][s]),
                'vol_phys': metrics(V[s], P['vol_phys'][s]), 'vol_power': metrics(V[s], P['vol_power'][s]),
                'mass_floor': metrics(M[s], P['mass_floor'][s]), 'vol_floor': metrics(V[s], P['vol_floor'][s])}
        res['by_reference_volume'] = bins
        out[gname] = res
        for i, r in enumerate(rows):
            records.append([gname, r['series'], r['part_number'], C[i], U[i], round(V[i], 3), M[i],
                            round(P['vol_phys'][i], 3), round(P['vol_power'][i], 3),
                            round(P['mass_phys'][i], 2), round(P['mass_power'][i], 2),
                            round(100 * (P['vol_phys'][i] / V[i] - 1), 1), round(100 * (P['mass_phys'][i] / M[i] - 1), 1),
                            round(P['core_frac'][i], 3)])
    write_csv(OUT / 'physics_model_dev_predictions.csv',
              ['grouping', 'series', 'part_number', 'C_uF', 'U_V', 'ref_volume_cm3', 'ref_mass_g',
               'pred_volume_physics', 'pred_volume_power', 'pred_mass_physics', 'pred_mass_power',
               'volume_error_physics_pct', 'mass_error_physics_pct', 'predicted_core_fraction'], records)
    return out


# ----------------------------------------------------------------- part B
def tdk_rows():
    """Source-checked TDK candidates, voltage harmonised to 85 degC, H/M duplicates merged.

    B3277 D/E/G/J/T (MKP_B32774_778) tables print VR at 70 degC; it is mapped to Vop at 85 degC.
    H, M, X/Y/Z, P and B3267 datasheets define VR at 85 degC already (rated temperature +85 degC).
    """
    tdk = load_csv(ROOT / 'Working data' / 'tdk_dc_link_complete_candidates.csv')
    audit = {r['part_number_pattern']: r['electrical_table_status'] for r in load_csv(ROOT / 'Working data' / 'tdk_electrical_source_audit.csv')}
    out, seen = [], set()
    for r in tdk:
        if audit.get(r['part_number_pattern']) != 'matched':
            continue
        r = dict(r)
        vr = int(float(r['rated_voltage_VDC']))
        r['U85'] = str(TDK_VOP85[vr] if r['series'] == 'B3277_D_E_G_J_T' else vr)
        r['mass_g'] = r['case_weight_g']
        r['part'] = r['part_number_pattern']
        r['family'] = 'B3277_H/M' if r['series'] in ('B3277_H', 'B3277_M') else r['series']
        key = tuple(r[k] for k in ('capacitance_uF', 'U85', 'width_mm', 'height_mm', 'length_mm', 'case_weight_g'))
        if key in seen:          # B3277 H and M list identical C, U, box and chart mass
            continue
        seen.add(key); out.append(r)
    return out


def calibrated_density(box_pred, box_ref, mass, rows):
    """Construction-class density, leave-one-box-out: the density (mass / reference box volume)
    is estimated from the family's other packages and multiplied by the frozen model's predicted
    volume. It is a physical density, so volume errors are NOT absorbed."""
    boxes = [(r['width_mm'], r['height_mm'], r['length_mm']) for r in rows]
    pred = np.full(len(rows), np.nan)
    for b in set(boxes):
        te = np.array([x == b for x in boxes]); tr = ~te
        if tr.any():
            pred[te] = fit_density(box_ref[tr], mass[tr]) * box_pred[te]
    return pred


def heldout(dev_rows, all_rows):
    C, U, V, M = arrays(dev_rows)
    p = fit_volume(C, U, V)
    core, box = geometry(C, U, p)
    rho = fit_density(box, M)
    pw_v = fit_power(C, U, V); pw_m = fit_power(C, U, M)
    frozen = {**{k: p[k] for k in ('v_star_V', 'alpha', 'beta_mm', 'floor_cm3')}, 'effective_density': rho,
              'two_density_test': fit_split(core, box, M),
              'implied_min_field_slope_V_per_um': implied_field(p['alpha']),
              'implied_thickness_offset_um_at_that_field': p['v_star_V'] / implied_field(p['alpha']),
              'input_range': {'C_uF': [float(C.min()), float(C.max())], 'U_V': [float(U.min()), float(U.max())]}}

    sets = {}
    s_rows = [dict(r, part=r['part_number'], family='MKP1848S') for r in all_rows if r['series'] == 'MKP1848S' and r['mass_g']]
    sets['Vishay MKP1848S'] = s_rows
    tdk = tdk_rows()
    sets['TDK all families (unique, 85 degC)'] = tdk
    sets['TDK B3277 families (unique, 85 degC)'] = [r for r in tdk if r['family'] != 'B3267_D_G_J_T']
    for f in sorted({r['family'] for r in tdk}):
        sets[f'TDK {f}'] = [r for r in tdk if r['family'] == f]

    results = {'frozen_model': frozen, 'sets': {}}
    records = []
    for name, rs in sets.items():
        c, u, v, m = arrays(rs, volt='U85' if name.startswith('TDK') else 'rated_voltage_V')
        _, box_h = geometry(c, u, p)
        mp = rho * box_h
        mp_cal = np.zeros(len(rs))
        fams = np.array([r['family'] for r in rs])
        for f in set(fams):                       # calibrate within each family separately
            idx = fams == f
            mp_cal[idx] = calibrated_density(box_h[idx], v[idx], m[idx], [r for r, k in zip(rs, idx) if k])
        ok = np.isfinite(mp_cal)
        vp_pw = pred_power(pw_v, c, u); mp_pw = pred_power(pw_m, c, u)
        outside = int(np.sum((c < C.min()) | (c > C.max()) | (u < U.min()) | (u > U.max())))
        results['sets'][name] = {
            'rows': len(rs), 'rows_outside_development_C_or_U_range': outside,
            'reference_mass_over_volume_median': float(np.median(m / v)),
            'volume': {'physics': metrics(v, box_h), 'power_law': metrics(v, vp_pw)},
            'mass': {'zero_shot_physics_dev_density': metrics(m, mp), 'power_law': metrics(m, mp_pw),
                     'family_calibrated_density_leave_one_box_out': metrics(m[ok], mp_cal[ok])}}
        if name in ('Vishay MKP1848S', 'TDK all families (unique, 85 degC)'):
            for i, r in enumerate(rs):
                records.append([name, r['family'], r['part'], c[i], u[i], round(v[i], 3), m[i], round(box_h[i], 3),
                                round(vp_pw[i], 3), round(mp[i], 2), round(mp_cal[i], 2), round(mp_pw[i], 2),
                                round(100 * (box_h[i] / v[i] - 1), 1), round(100 * (mp[i] / m[i] - 1), 1),
                                round(100 * (mp_cal[i] / m[i] - 1), 1)])
    write_csv(OUT / 'physics_model_heldout_predictions.csv',
              ['set', 'series', 'part', 'C_uF', 'U_V', 'ref_volume_cm3', 'ref_mass_g', 'pred_volume_physics',
               'pred_volume_power', 'pred_mass_physics', 'pred_mass_family_calibrated', 'pred_mass_power',
               'volume_error_physics_pct', 'mass_error_physics_pct', 'mass_error_family_calibrated_pct'], records)
    return results, p, rho


# ----------------------------------------------------------------- figures
def figures(dev_rows, all_rows, p, rho):
    C, U, V, M = arrays(dev_rows)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    # (a) cube-root length vs dielectric proxy
    x = proxy(C, U, p['v_star_V'])
    for u in sorted(set(U)):
        s = U == u; ax[0].scatter(x[s], 10 * V[s] ** (1 / 3), s=14, label=f'{int(u)} V')
    xx = np.linspace(0, x.max() * 1.05, 50)
    ax[0].plot(xx, p['alpha'] * xx + p['beta_mm'], 'k-', lw=1.5, label='fit')
    ax[0].axhline(p['beta_mm'], color='grey', ls=':', lw=1)
    ax[0].set_xlabel('[C (V* + U)^2]^(1/3)   (uF^1/3 kV^2/3)'); ax[0].set_ylabel('equivalent cube side V_box^(1/3)  (mm)')
    ax[0].set_title(f'Volume law: V*={p["v_star_V"]:.0f} V, beta={p["beta_mm"]:.1f} mm'); ax[0].legend(fontsize=7, ncol=2)
    # (b) effective density vs size, dev + S
    s_rows = [r for r in all_rows if r['series'] == 'MKP1848S' and r['mass_g']]
    Cs, Us, Vs, Ms = arrays(s_rows)
    ax[1].scatter(V, M / V, s=12, label='MKP1848 + MKP1848C (dev)')
    ax[1].scatter(Vs, Ms / Vs, s=12, label='MKP1848S (reserved)')
    for d, lab in [(0.905, 'BOPP 0.905'), (1.5, 'filled epoxy / PBT-GF ~1.5')]:
        ax[1].axhline(d, ls='--', lw=1, color='grey'); ax[1].text(V.max() * 0.25, d + 0.015, lab, fontsize=7)
    ax[1].set_xscale('log'); ax[1].set_xlabel('body volume (cm3)'); ax[1].set_ylabel('mass / body volume (g/cm3)')
    ax[1].set_title('Effective density is flat with size'); ax[1].legend(fontsize=7)
    # (c) predicted core share of box
    vv = np.geomspace(3, 600, 100); L = 10 * vv ** (1 / 3)
    ax[2].plot(vv, 100 * np.clip(1 - p['beta_mm'] / L, 0, 1) ** 3, 'k-')
    ax[2].set_xscale('log'); ax[2].set_ylim(0, 100)
    ax[2].set_xlabel('body volume (cm3)'); ax[2].set_ylabel('wound-element share of box (%)')
    ax[2].set_title('Implied element share (from fitted beta)')
    fig.tight_layout(); fig.savefig(OUT / 'physics_model_overview.png', dpi=140); plt.close(fig)

    # Predicted vs reference: development out-of-fold (unseen specs) and frozen-model held-out sets
    dev_pred = [r for r in load_csv(OUT / 'physics_model_dev_predictions.csv') if r['grouping'] == 'electrical_specifications']
    held = load_csv(OUT / 'physics_model_heldout_predictions.csv')
    groups = [('Dev MKP1848/C (out-of-fold)', dev_pred, 'ref_volume_cm3', 'pred_volume_physics', 'ref_mass_g', 'pred_mass_physics'),
              ('MKP1848S (held out)', [r for r in held if r['set'].startswith('Vishay')], 'ref_volume_cm3', 'pred_volume_physics', 'ref_mass_g', 'pred_mass_family_calibrated'),
              ('TDK B3277 (held out, chart mass)', [r for r in held if r['set'].startswith('TDK') and 'B3267' not in r['series']], 'ref_volume_cm3', 'pred_volume_physics', 'ref_mass_g', 'pred_mass_family_calibrated'),
              ('TDK B3267 (held out, chart mass)', [r for r in held if 'B3267' in r['series']], 'ref_volume_cm3', 'pred_volume_physics', 'ref_mass_g', 'pred_mass_family_calibrated')]
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.2))
    for name, rs, rv, pv, rm, pm in groups:
        ax[0].scatter([float(r[rv]) for r in rs], [float(r[pv]) for r in rs], s=10, alpha=0.6, label=name)
        ax[1].scatter([float(r[rm]) for r in rs], [float(r[pm]) for r in rs], s=10, alpha=0.6, label=name)
    for a, unit in zip(ax, ('body volume (cm3)', 'mass (g)')):
        lim = [2, 1000]; a.plot(lim, lim, 'k-', lw=1)
        a.plot(lim, [v * 1.25 for v in lim], 'k:', lw=0.8); a.plot(lim, [v * 0.8 for v in lim], 'k:', lw=0.8)
        a.set_xscale('log'); a.set_yscale('log'); a.set_xlim(lim); a.set_ylim(lim)
        a.set_xlabel('reference ' + unit); a.set_ylabel('predicted ' + unit); a.legend(fontsize=7)
    ax[0].set_title('Volume (dotted: +25 % / -20 %)'); ax[1].set_title('Mass: dev density (dev), family-calibrated density (held out)')
    fig.tight_layout(); fig.savefig(OUT / 'physics_model_pred_vs_ref.png', dpi=140); plt.close(fig)


def main():
    all_rows = load_csv(ROOT / 'Working data' / 'film_capacitors_working.csv')
    excluded = quality_flags(all_rows)
    dev = [r for r in all_rows if r['series'] in ('MKP1848', 'MKP1848C') and r['mass_g'] and r['part_number'] not in excluded]
    if len(dev) != 328:
        raise ValueError('Expected 328 development rows (334 minus 6 excluded)')
    result = {'description': __doc__.strip().split('\n')[0], 'excluded_parts': sorted(excluded),
              'development_cv': development(dev)}
    held, p, rho = heldout(dev, all_rows)
    result['heldout'] = held
    figures(dev, all_rows, p, rho)
    (OUT / 'physics_model.json').write_text(json.dumps(result, indent=2))
    d = result['development_cv']['electrical_specifications']
    print('DEV (unseen specs)  volume physics', round(d['volume']['physics']['mae'], 2), 'power', round(d['volume']['power_law']['mae'], 2),
          '| mass physics', round(d['mass']['physics_density']['mae'], 2), 'power', round(d['mass']['power_law']['mae'], 2))
    for k, v in held['sets'].items():
        print(f"{k:42s} n={v['rows']:4d}  vol med APE phys {v['volume']['physics']['median_ape_pct']:5.1f}% pow {v['volume']['power_law']['median_ape_pct']:5.1f}%"
              f" | mass zero-shot {v['mass']['zero_shot_physics_dev_density']['median_ape_pct']:5.1f}% calibrated {v['mass']['family_calibrated_density_leave_one_box_out']['median_ape_pct']:5.1f}% pow {v['mass']['power_law']['median_ape_pct']:5.1f}%")


if __name__ == '__main__':
    main()
