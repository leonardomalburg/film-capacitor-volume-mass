"""Family-similarity generalization study and macro-group correction factors.

1. Families are placed in macro groups and on a similarity scale relative to the anchor
   family (Vishay MKP1848C) using datasheet descriptors only, never model errors:
     level 0  anchor            Vishay MKP1848C
     level 1  same group (G1)   TDK B3277 D/E/G/J, TDK B3277 X/Y/Z
     level 2  ruggedized (G2)   Vishay MKP1848 (AEC-Q200), TDK B3277 H/M (THB, AEC-Q200D)
     level 3  low-profile (G3)  Vishay MKP1848S, TDK B3277 T
     level 4  high-temp (G4)    TDK B3277 P (automotive, 105-125 degC derating)
     level 5  older gen (G5)    TDK B3267 D/G/J/T (2009 DC-link generation)
2. Progressive training: stage k trains the 4-parameter physics model (shared V*, alpha, beta
   and one density) on levels 0..k, every family weighted equally. Each stage reports
   grouped CV inside the pool (leave-package-out), the next level and all later levels.
3. A measured dissimilarity per family (zero-shot volume bias of the anchor-only model)
   is compared with the a-priori scale.
4. Corrected model: one shared physics law, one volume factor k_g per macro group (G1 = 1) fitted
   jointly, and a density looked up by (manufacturer, group), else manufacturer, else all:
        V = k_g * V_shared(C, U),   m = rho * V.
   User inputs: C, U (85 degC rating), macro group, manufacturer.
   Evaluated as (a) a NEW family of a known group: leave-one-family-out; (b) a KNOWN family:
   leave-one-package-out. Scenario 0 (generic, no corrections, leave-one-family-out) is the reference.

Voltages: Vishay U_NDC at 85 degC; TDK harmonized to 85 degC. TDK masses are chart values
(about +/-30 %), Vishay masses are per-part catalog values; mass metrics are reported per family.
Run: python family_generalization.py   (needs NumPy, matplotlib)
"""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import load_csv, excluded_parts
from physics_informed_model import proxy, metrics, write_csv, tdk_rows, V_STAR_GRID

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'Results'
OUT.mkdir(exist_ok=True)

FAMILIES = {   # family: (manufacturer, macro group, similarity level, group description)
    'Vishay MKP1848C': ('Vishay', 'G1', 0),
    'TDK B3277 D/E/G/J': ('TDK', 'G1', 1),
    'TDK B3277 X/Y/Z': ('TDK', 'G1', 1),
    'Vishay MKP1848': ('Vishay', 'G2', 2),
    'TDK B3277 H/M': ('TDK', 'G2', 2),
    'Vishay MKP1848S': ('Vishay', 'G3', 3),
    'TDK B3277 T': ('TDK', 'G3', 3),
    'TDK B3277 P': ('TDK', 'G4', 4),
    'TDK B3267': ('TDK', 'G5', 5),
}
GROUPS = {'G1': 'Standard industrial DC-link (85 degC rated, compact)',
          'G2': 'Ruggedized DC-link (AEC-Q200 / humidity THB)',
          'G3': 'Low-profile / slim DC-link',
          'G4': 'High-temperature automotive DC-link (105-125 degC)',
          'G5': 'Older-generation DC-link'}


# ----------------------------------------------------------------- data
def load_all():
    rows = []
    excluded = excluded_parts(ROOT)
    for r in load_csv(ROOT / 'Working data' / 'film_capacitors_working.csv'):
        if r['series'] in ('MKP1848C', 'MKP1848', 'MKP1848S') and r['mass_g'] and r['part_number'] not in excluded:
            rows.append({'family': 'Vishay ' + r['series'], 'part': r['part_number'], 'C': float(r['capacitance_uF']),
                         'U': float(r['rated_voltage_V']), 'W': r['width_mm'], 'H': r['height_mm'], 'L': r['length_mm'],
                         'mass': float(r['mass_g']), 'mass_label': 'catalog per part'})
    for r in tdk_rows():
        s = r['family']
        if s == 'B3277_D_E_G_J_T':
            fam = 'TDK B3277 T' if r['part'][6] == 'T' else 'TDK B3277 D/E/G/J'
        else:
            fam = {'B3277_X_Y_Z': 'TDK B3277 X/Y/Z', 'B3277_H/M': 'TDK B3277 H/M', 'B3277_P': 'TDK B3277 P',
                   'B3267_D_G_J_T': 'TDK B3267'}[s]
        rows.append({'family': fam, 'part': r['part'], 'C': float(r['capacitance_uF']), 'U': float(r['U85']),
                     'W': r['width_mm'], 'H': r['height_mm'], 'L': r['length_mm'], 'mass': float(r['mass_g']),
                     'mass_label': 'TDK chart (+/-30 %)'})
    for r in rows:
        r['V'] = float(r['W']) * float(r['H']) * float(r['L']) / 1000
        r['box'] = (r['family'], r['W'], r['H'], r['L'])
        r['manufacturer'], r['group'], r['level'] = FAMILIES[r['family']]
    return rows


def cols(rows):
    return (np.array([r['C'] for r in rows]), np.array([r['U'] for r in rows]),
            np.array([r['V'] for r in rows]), np.array([r['mass'] for r in rows]))


def family_weights(rows):
    n = defaultdict(int)
    for r in rows:
        n[r['family']] += 1
    return np.array([1.0 / n[r['family']] for r in rows])


# ----------------------------------------------------------------- weighted physics model
def fit_volume_w(C, U, V, w):
    L = 10 * V ** (1 / 3); ww = np.sqrt(w) / L
    best = None
    for vs in V_STAR_GRID:
        x = proxy(C, U, vs); A = np.column_stack((x, np.ones_like(x)))
        co = np.linalg.lstsq(A * ww[:, None], L * ww, rcond=None)[0]
        if co[1] < 0:
            co = np.array([np.sum(x * L * ww ** 2) / np.sum(x * x * ww ** 2), 0.0])
        if co[0] <= 0:
            continue
        e = float(np.sum(((A @ co - L) * ww) ** 2))
        if best is None or e < best['sse']:
            best = {'sse': e, 'v_star_V': float(vs), 'alpha': float(co[0]), 'beta_mm': float(co[1])}
    return best


def vol_pred(C, U, p):
    return ((p['alpha'] * proxy(C, U, p['v_star_V']) + p['beta_mm']) / 10) ** 3


def density_w(V, M, w):
    """Relative-error least-squares density: minimise sum w (rho V/M - 1)^2."""
    return float(np.sum(w * V / M) / np.sum(w * (V / M) ** 2))


def fit_generic(rows):
    C, U, V, M = cols(rows); w = family_weights(rows)
    p = fit_volume_w(C, U, V, w)
    p['density'] = density_w(vol_pred(C, U, p), M, w)
    return p


REF_GROUP = 'G1'


def fit_grouped(rows, n_iter=15):
    """Shared physics law plus one multiplicative volume factor per macro group (reference group
    G1 fixed at 1), fitted by alternating least squares; every family weighted equally."""
    C, U, V, M = cols(rows); w = family_weights(rows)
    g = np.array([r['group'] for r in rows]); groups = sorted(set(g))
    k = {x: 1.0 for x in groups}
    for _ in range(n_iter):
        kk = np.array([k[x] for x in g])
        p = fit_volume_w(C, U, V / kk, w)
        base = vol_pred(C, U, p)
        for x in groups:
            s = g == x
            k[x] = float(np.exp(np.sum(w[s] * np.log(V[s] / base[s])) / np.sum(w[s])))
        if REF_GROUP in k:                       # renormalise so the reference group is exactly 1
            ref = k[REF_GROUP]; k = {x: v / ref for x, v in k.items()}
    kk = np.array([k[x] for x in g])
    p = fit_volume_w(C, U, V / kk, w)
    p['volume_factor'] = k
    return p


def densities(rows):
    """Mass / reference volume, each family weighted equally, at three levels of detail."""
    out = {}
    for key_fn, name in ((lambda r: (r['manufacturer'], r['group']), 'manufacturer_group'),
                         (lambda r: r['manufacturer'], 'manufacturer'), (lambda r: 'all', 'all')):
        d = defaultdict(list)
        for r in rows:
            d[key_fn(r)].append(r)
        out[name] = {}
        for key, rs in d.items():
            _, _, V, M = cols(rs)
            out[name][key if isinstance(key, str) else ' / '.join(key)] = density_w(V, M, family_weights(rs))
    return out


def lookup_density(dens, r):
    for name, key in (('manufacturer_group', f"{r['manufacturer']} / {r['group']}"), ('manufacturer', r['manufacturer']), ('all', 'all')):
        if key in dens[name]:
            return dens[name][key], name
    raise KeyError


def summary(rows, pv, pm):
    """Metrics per family and pooled (pooled = median over families of family medians, so large
    families do not dominate)."""
    fam = defaultdict(list)
    for i, r in enumerate(rows):
        fam[r['family']].append(i)
    per = {}
    for f, idx in fam.items():
        idx = np.array(idx)
        _, _, V, M = cols([rows[i] for i in idx])
        per[f] = {'volume': metrics(V, pv[idx]), 'mass': metrics(M, pm[idx])}
    pooled = {'volume_median_ape_pct_median_over_families': float(np.median([v['volume']['median_ape_pct'] for v in per.values()])),
              'mass_median_ape_pct_median_over_families': float(np.median([v['mass']['median_ape_pct'] for v in per.values()])),
              'volume_p90_ape_pct_median_over_families': float(np.median([v['volume']['p90_ape_pct'] for v in per.values()])),
              'mass_p90_ape_pct_median_over_families': float(np.median([v['mass']['p90_ape_pct'] for v in per.values()]))}
    return {'families': per, 'pooled': pooled}


def package_folds(rows, n_folds=5):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r['box']].append(i)
    bins = [[] for _ in range(n_folds)]
    for key, idx in sorted(groups.items(), key=lambda kv: (-len(kv[1]), str(kv[0]))):
        min(bins, key=len).extend(idx)
    return [np.array(b) for b in bins if b]


# ----------------------------------------------------------------- studies
def progressive(rows):
    levels = sorted({r['level'] for r in rows})
    stages = []
    for k in levels:
        pool = [r for r in rows if r['level'] <= k]
        # in-pool grouped CV (leave packages out)
        pv = np.zeros(len(pool)); pm = np.zeros(len(pool))
        for te in package_folds(pool):
            tr = np.setdiff1d(np.arange(len(pool)), te)
            p = fit_generic([pool[i] for i in tr])
            C, U, _, _ = cols([pool[i] for i in te])
            pv[te] = vol_pred(C, U, p); pm[te] = p['density'] * pv[te]
        stage = {'trained_on_levels': f'0..{k}', 'families': sorted({r['family'] for r in pool}),
                 'in_pool_cv': summary(pool, pv, pm)}
        p = fit_generic(pool)
        stage['parameters'] = {kk: p[kk] for kk in ('v_star_V', 'alpha', 'beta_mm', 'density')}
        for name, sel in (('next_level', lambda r: r['level'] == k + 1), ('all_later_levels', lambda r: r['level'] > k)):
            test = [r for r in rows if sel(r)]
            if test:
                C, U, _, _ = cols(test); v = vol_pred(C, U, p)
                stage[name] = summary(test, v, p['density'] * v)
        stages.append(stage)
    return stages


def measured_dissimilarity(rows):
    anchor = [r for r in rows if r['level'] == 0]
    p = fit_generic(anchor)
    out = {}
    for f in FAMILIES:
        rs = [r for r in rows if r['family'] == f]
        C, U, V, M = cols(rs)
        lv = np.log(vol_pred(C, U, p) / V)
        dens = M / V
        out[f] = {'level': FAMILIES[f][2], 'group': FAMILIES[f][1], 'rows': len(rs),
                  'median_volume_bias_pct': float((np.exp(np.median(lv)) - 1) * 100),
                  'median_abs_volume_error_pct': float(np.median(np.abs(np.exp(lv) - 1)) * 100),
                  'median_mass_over_volume': float(np.median(dens))}
    lev = np.array([v['level'] for v in out.values()]); dis = np.array([v['median_abs_volume_error_pct'] for v in out.values()])
    rank = lambda a: np.argsort(np.argsort(a))
    rho = float(np.corrcoef(rank(lev), rank(dis))[0, 1])
    return out, rho


def corrected_model(rows):
    """Generic + corrections. Inputs a user gives: C, U, macro group, manufacturer.
    Scenario 0: generic only (no group, no manufacturer), leave-one-family-out.
    Scenario A: new family of a known group: group volume factor from the other families of that
                group, density from the most specific (manufacturer, group) / manufacturer / all
                level available without this family. Leave-one-family-out.
    Scenario B: known family: same, leave-one-package-out (10 folds)."""
    n = len(rows)
    fams = sorted({r['family'] for r in rows})
    pvG = np.zeros(n); pmG = np.zeros(n); pvA = np.full(n, np.nan); pmA = np.full(n, np.nan)
    level_used = [''] * n
    for f in fams:
        te = np.array([r['family'] == f for r in rows]); train = [r for r, t in zip(rows, te) if not t]
        test_idx = np.where(te)[0]
        C, U, _, _ = cols([rows[i] for i in test_idx])
        p0 = fit_generic(train)
        pvG[te] = vol_pred(C, U, p0); pmG[te] = p0['density'] * pvG[te]
        g = FAMILIES[f][1]
        if g in {r['group'] for r in train}:
            p = fit_grouped(train); dens = densities(train)
            v = p['volume_factor'][g] * vol_pred(C, U, p)
            for j, i in enumerate(test_idx):
                rho, lvl = lookup_density(dens, rows[i]); pvA[i] = v[j]; pmA[i] = rho * v[j]; level_used[i] = lvl
    pvB = np.zeros(n); pmB = np.zeros(n)
    for te in package_folds(rows, n_folds=10):
        train = [rows[i] for i in np.setdiff1d(np.arange(n), te)]
        p = fit_grouped(train); dens = densities(train)
        for i in te:
            r = rows[i]
            pvB[i] = p['volume_factor'][r['group']] * vol_pred(np.array([r['C']]), np.array([r['U']]), p)[0]
            pmB[i] = lookup_density(dens, r)[0] * pvB[i]
    okA = np.isfinite(pvA)
    res = {'generic_only_leave_one_family_out': summary(rows, pvG, pmG),
           'new_family_in_known_group_leave_one_family_out': summary([r for r, o in zip(rows, okA) if o], pvA[okA], pmA[okA]),
           'known_family_leave_one_package_out': summary(rows, pvB, pmB)}
    res['new_family_in_known_group_leave_one_family_out']['density_level_used'] = {
        f: level_used[[r['family'] for r in rows].index(f)] for f in fams if okA[[r['family'] for r in rows].index(f)]}
    p = fit_grouped(rows)
    res['final_coefficients'] = {
        'shared_volume_law': {kk: p[kk] for kk in ('v_star_V', 'alpha', 'beta_mm')},
        'macro_group_volume_factor': {g: {'factor': v, 'description': GROUPS[g],
                                          'families': sorted({r['family'] for r in rows if r['group'] == g})}
                                      for g, v in p['volume_factor'].items()},
        'density_g_per_cm3': densities(rows)}
    recs = [[r['family'], r['manufacturer'], r['group'], r['level'], r['part'], r['C'], r['U'], round(r['V'], 3), r['mass'],
             r['mass_label'], round(pvG[i], 3), round(pmG[i], 2), '' if not okA[i] else round(pvA[i], 3),
             '' if not okA[i] else round(pmA[i], 2), round(pvB[i], 3), round(pmB[i], 2)] for i, r in enumerate(rows)]
    write_csv(OUT / 'family_generalization_predictions.csv',
              ['family', 'manufacturer', 'macro_group', 'similarity_level', 'part', 'C_uF', 'U85_V', 'ref_volume_cm3', 'ref_mass_g',
               'mass_label', 'generic_LOFO_volume', 'generic_LOFO_mass', 'corrected_new_family_volume', 'corrected_new_family_mass',
               'corrected_known_family_volume', 'corrected_known_family_mass'], recs)
    return res


# ----------------------------------------------------------------- figure
def figure(stages, dissim, corr):
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    ks = range(len(stages))
    for key, lab, mk in (('in_pool_cv', 'in pool (CV)', 'o-'), ('next_level', 'next level', 's--')):
        vv = [s[key]['pooled']['volume_median_ape_pct_median_over_families'] if key in s else np.nan for s in stages]
        mm = [s[key]['pooled']['mass_median_ape_pct_median_over_families'] if key in s else np.nan for s in stages]
        ax[0].plot(ks, vv, mk, label=f'volume, {lab}'); ax[0].plot(ks, mm, mk, alpha=0.5, label=f'mass, {lab}')
    ax[0].set_xticks(list(ks)); ax[0].set_xticklabels([f'0..{k}' for k in ks])
    ax[0].set_xlabel('training pool (similarity levels)'); ax[0].set_ylabel('median APE (%), median over families')
    ax[0].set_title('Progressive training'); ax[0].legend(fontsize=7)
    for f, d in dissim.items():
        ax[1].scatter(d['level'], d['median_volume_bias_pct'], s=30)
        ax[1].annotate(f.replace('Vishay ', 'V ').replace('TDK ', 'T '), (d['level'], d['median_volume_bias_pct']), fontsize=7,
                       xytext=(4, 2), textcoords='offset points')
    ax[1].axhline(0, color='k', lw=0.8); ax[1].set_xlabel('a-priori similarity level'); ax[1].set_ylabel('anchor-model volume bias (%)')
    ax[1].set_title('Measured dissimilarity vs a-priori scale')
    fams = list(FAMILIES)
    for j, (key, lab) in enumerate((('generic_only_leave_one_family_out', 'generic, unseen family'),
                                    ('new_family_in_known_group_leave_one_family_out', 'group-corrected, new family'),
                                    ('known_family_leave_one_package_out', 'group-corrected, known family'))):
        vals = [corr[key]['families'].get(f, {}).get('mass', {}).get('median_ape_pct', np.nan) for f in fams]
        ax[2].bar(np.arange(len(fams)) + (j - 1) * 0.27, vals, 0.27, label=lab)
    ax[2].set_xticks(range(len(fams))); ax[2].set_xticklabels([f.replace('Vishay ', 'V ').replace('TDK ', 'T ') for f in fams], rotation=45, ha='right', fontsize=7)
    ax[2].set_ylabel('mass median APE (%)'); ax[2].set_title('Macro-group correction'); ax[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / 'family_generalization.png', dpi=140); plt.close(fig)


def main():
    rows = load_all()
    stages = progressive(rows)
    dissim, rho = measured_dissimilarity(rows)
    corr = corrected_model(rows)
    res = {'families': {f: {'manufacturer': a, 'group': g, 'level': l, 'rows': sum(r['family'] == f for r in rows)}
                        for f, (a, g, l) in FAMILIES.items()},
           'groups': GROUPS, 'progressive': stages,
           'measured_dissimilarity_anchor_model': dissim, 'spearman_level_vs_measured_dissimilarity': rho,
           'group_correction': corr}
    (OUT / 'family_generalization.json').write_text(json.dumps(res, indent=2))
    figure(stages, dissim, corr)
    for s in stages:
        line = f"pool {s['trained_on_levels']}: in-pool vol {s['in_pool_cv']['pooled']['volume_median_ape_pct_median_over_families']:.1f}% mass {s['in_pool_cv']['pooled']['mass_median_ape_pct_median_over_families']:.1f}%"
        if 'next_level' in s:
            line += f" | next vol {s['next_level']['pooled']['volume_median_ape_pct_median_over_families']:.1f}% mass {s['next_level']['pooled']['mass_median_ape_pct_median_over_families']:.1f}%"
        print(line)
    print('Spearman(level, measured dissimilarity) =', round(rho, 2))
    for k in ('generic_only_leave_one_family_out', 'new_family_in_known_group_leave_one_family_out', 'known_family_leave_one_package_out'):
        print(k, {a: round(b, 1) for a, b in corr[k]['pooled'].items()})


if __name__ == '__main__':
    main()
