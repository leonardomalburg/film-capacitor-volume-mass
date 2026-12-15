"""Published estimation approaches applied to this project's data, plus the final summary figures.

Published models used (equations as given by the authors; only applied, never refitted):
  [B24] Brooks, Zou, Coday, Ge, Ellis, Pilawa-Podgurski, "On the Size and Weight of Passive Components:
        Scaling Trends for High-Density Power Converter Designs", IEEE TPEL 39(7), 8459-8477, 2024.
        Film capacitors, 92 weighed parts, box volume. Mean fit D = 1.26 g/cm3.
        Power fit D = 1.15 * Vr^-0.0411 * C^-0.0222 (Vr in V, C in F; units inferred from the paper's figure axes).
  [Z]   Zou, Brooks, Coday, Ellis, Pilawa-Podgurski, "On the Size and Weight of Passive Components: Scaling
        Trends for High-Density Power Converter Designs", IEEE COMPEL 2022 (conference version). PP film: mean fit D = 1.10 g/cm3; power fit D = 0.934 * Vr^-0.0207 * C^-0.0250.
  [MIT] Chen, Afridi, Perreault (stacked switched capacitor energy buffer work): film capacitors have peak
        energy densities of about 0.1 J/cm3, i.e. V = (C U^2 / 2) / 0.1 J/cm3. Used here as the
        constant-energy-density sizing rule common in converter optimization.
Comparisons:
  1. Mass from KNOWN box volume (the problem [B24] and [Z] solve), Vishay and TDK parts.
     This project: family density, leave-one-box-out.
  2. Volume from C and U only, all four manufacturers. This project: v1 equation, using the validation
     scenario of each set (new family of a known group where possible, zero-shot for WIMA/KEMET).
     Constant energy density: the 0.1 J/cm3 rule and the best constant fitted on all Vishay+TDK parts.
  3. Mass from C and U only: this project's volume times its family density, versus this project's
     volume times the [B24] power-fit density (a hybrid that needs no own mass data).
Figures: Results/fig_main_pred_vs_ref.png, fig_energy_density_vs_voltage.png, fig_literature_mass.png, fig_literature_volume.png,
         fig_third_manufacturer.png, fig_error_summary.png
Run after family_generalization.py and third_manufacturer_test.py.
"""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import load_csv
from family_generalization import load_all, cols, density_w, family_weights
from predict import V_STAR, ALPHA, BETA, GROUPS

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'Results'
BLUE, ORANGE, AQUA, GREY, INK, INK2 = '#257de0', '#f47230', '#00b894', '#9a9a9a', '#191919', '#666666'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#bdbdbd', 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.titlecolor': INK, 'axes.titlesize': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#ececec', 'grid.linewidth': 0.6,
                     'legend.frameon': False, 'figure.dpi': 140})


def D_brooks(U, C_uF):
    return 1.15 * U ** -0.0411 * (C_uF * 1e-6) ** -0.0222


def D_zou(U, C_uF):
    return 0.934 * U ** -0.0207 * (C_uF * 1e-6) ** -0.0250


def ape(ref, pred):
    return np.abs(pred / ref - 1) * 100


def summary(ref, pred):
    a = ape(ref, pred)
    return {'n': int(len(a)), 'mpe_pct': float(a.mean()), 'median_ape_pct': float(np.median(a)), 'p90_ape_pct': float(np.percentile(a, 90))}


def v1_volume(C, U, g):
    x = (C * ((V_STAR + U) / 1000.0) ** 2) ** (1 / 3)
    return GROUPS[g][0] * ((ALPHA * x + BETA) / 10.0) ** 3


def loo_box_density(rows):
    """Known family, known volume: density from the family's other boxes (leave-one-box-out);
    a single-box family uses the same manufacturer's other families."""
    pred = np.zeros(len(rows))
    fam = defaultdict(list)
    for i, r in enumerate(rows):
        fam[r['family']].append(i)
    for f, idx in fam.items():
        boxes = defaultdict(list)
        for i in idx:
            boxes[(rows[i]['W'], rows[i]['H'], rows[i]['L'])].append(i)
        for b, te in boxes.items():
            tr = [i for i in idx if i not in te]
            if not tr:   # single-box family (TDK B3277 T): same manufacturer's other families
                tr = [i for i, r in enumerate(rows) if r['manufacturer'] == rows[te[0]]['manufacturer'] and r['family'] != f]
            _, _, V, M = cols([rows[i] for i in tr])
            rho = density_w(V, M, np.ones(len(tr)))
            for i in te:
                pred[i] = rho * rows[i]['V']
    return pred


def main():
    rows = load_all()
    C, U, V, M = cols(rows)
    man = np.array([r['manufacturer'] for r in rows])
    res = {'published_models': {
        'Brooks2024_film_mean_D': 1.26, 'Brooks2024_film_power': 'D = 1.15 Vr^-0.0411 C^-0.0222 (V, F)',
        'Zou_PP_mean_D': 1.10, 'Zou_PP_power': 'D = 0.934 Vr^-0.0207 C^-0.0250 (V, F)',
        'MIT_energy_density_J_per_cm3': 0.1}}

    # 1. mass from known volume
    mass_known = {'This project: family density (leave-one-box-out)': loo_box_density(rows),
                  'Brooks 2024 power fit (film)': D_brooks(U, C) * V,
                  'Brooks 2024 mean fit (film, 1.26)': 1.26 * V,
                  'Zou power fit (PP film)': D_zou(U, C) * V,
                  'Zou mean fit (PP film, 1.10)': 1.10 * V}
    res['mass_from_known_volume'] = {k: {m: summary(M[man == m], p[man == m]) for m in ('Vishay', 'TDK')} | {'all': summary(M, p)}
                                     for k, p in mass_known.items()}

    # 2. volume from C, U: this project's validated predictions per set
    fg = load_csv(OUT / 'family_generalization_predictions.csv')
    tm = load_csv(OUT / 'third_manufacturer_predictions.csv')
    sets = {}
    for name, sel in (('Vishay', lambda r: r['manufacturer'] == 'Vishay'), ('TDK', lambda r: r['manufacturer'] == 'TDK')):
        rs = [r for r in fg if sel(r)]
        ref = np.array([float(r['ref_volume_cm3']) for r in rs])
        ours = np.array([float(r['corrected_new_family_volume'] or r['corrected_known_family_volume']) for r in rs])
        sets[name] = (np.array([float(r['C_uF']) for r in rs]), np.array([float(r['U85_V']) for r in rs]), ref, ours)
    for name in ('WIMA', 'KEMET'):
        rs = [r for r in tm if r['manufacturer'] == name]
        sets[name] = (np.array([float(r['C_uF']) for r in rs]), np.array([float(r['U85_V']) for r in rs]),
                      np.array([float(r['ref_volume_cm3']) for r in rs]), np.array([float(r['pred_volume_primary']) for r in rs]))
    E_dev = 0.5 * C * 1e-6 * U ** 2
    gamma_fit = float(np.exp(np.mean(np.log(E_dev / V))))           # best constant J/cm3 on Vishay+TDK (in-sample)
    res['best_constant_energy_density_J_per_cm3_in_sample'] = gamma_fit
    vol = {}
    for name, (c, u, ref, ours) in sets.items():
        E = 0.5 * c * 1e-6 * u ** 2
        vol[name] = {'This project (validated scenario)': summary(ref, ours),
                     f'Constant energy density, best fit {gamma_fit:.3f} J/cm3 (in-sample)': summary(ref, E / gamma_fit),
                     'Constant energy density 0.1 J/cm3 [MIT]': summary(ref, E / 0.1)}
    res['volume_from_C_U'] = vol

    # 3. mass from C, U only (Vishay + TDK), this project's known-family volume
    ours_v = np.array([float(r['corrected_known_family_volume']) for r in fg])
    ours_m = np.array([float(r['corrected_known_family_mass']) for r in fg])
    refm = np.array([float(r['ref_mass_g']) for r in fg]); cc = np.array([float(r['C_uF']) for r in fg]); uu = np.array([float(r['U85_V']) for r in fg])
    res['mass_from_C_U'] = {'This project: volume x family density': summary(refm, ours_m),
                            'This project volume x Brooks 2024 power-fit density': summary(refm, ours_v * D_brooks(uu, cc))}
    (OUT / 'literature_comparison.json').write_text(json.dumps(res, indent=2))

    figures(rows, sets, res, gamma_fit, tm)
    for k, v in res['mass_from_known_volume'].items():
        print(f"{k:52s} MPE Vishay {v['Vishay']['mpe_pct']:5.1f}  TDK {v['TDK']['mpe_pct']:5.1f}  all {v['all']['mpe_pct']:5.1f}")
    for s, v in vol.items():
        print(s, {k[:28]: round(x['median_ape_pct'], 1) for k, x in v.items()})
    print({k: round(v['mpe_pct'], 1) for k, v in res['mass_from_C_U'].items()})


def figures(rows, sets, res, gamma_fit, tm):
    # A. box energy density vs voltage, one panel per manufacturer, with the G1 law at three capacitances
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.9), sharey=True)
    uu = np.linspace(250, 1700, 200)
    for ax, name in zip(axs, ('Vishay', 'TDK', 'WIMA', 'KEMET')):
        c, u, ref, _ = sets[name]
        E = 0.5 * c * 1e-6 * u ** 2
        ax.scatter(u, E / ref, s=9, color=BLUE, alpha=0.45, linewidths=0, label='catalog parts')
        for cval, ls in ((5, ':'), (30, '--'), (150, '-')):
            g = 0.5 * cval * 1e-6 * uu ** 2 / v1_volume(cval, uu, 'G1')
            ax.plot(uu, g, color=INK, lw=1.2, ls=ls, label=f'equation, G1, {cval} µF')
        ax.axhline(0.1, color=ORANGE, lw=1.6, label='0.1 J/cm³ rule of thumb')
        ax.set_title(f'{name} ({len(u)} parts)'); ax.set_xlabel('rated DC voltage at 85 °C (V)')
    axs[0].set_ylabel('stored energy / box volume (J/cm³)')
    axs[0].legend(fontsize=7, loc='upper left')
    fig.suptitle('Box energy density rises with voltage and size; one constant does not fit', x=0.01, ha='left', fontsize=11, color=INK)
    fig.tight_layout(); fig.savefig(OUT / 'fig_energy_density_vs_voltage.png'); plt.close(fig)

    # Main figure: predicted vs catalog volume, cross-validated (fitting data) and zero-shot (new manufacturers)
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.6), sharex=True, sharey=True)
    lim = [1.5, 700]
    panels = ((axs[0], (('Vishay', BLUE), ('TDK', ORANGE)), 'Vishay + TDK, cross-validated'),
              (axs[1], (('WIMA', BLUE), ('KEMET', ORANGE)), 'WIMA + KEMET, never used in fitting'))
    for ax, members, title in panels:
        allref, allp = [], []
        for name, col in members:
            _, _, ref, ours = sets[name]
            ax.scatter(ref, ours, s=10, color=col, alpha=0.55, linewidths=0, label=f'{name} ({len(ref)} parts)')
            allref.append(ref); allp.append(ours)
        r = np.concatenate(allref); q = np.concatenate(allp); a = ape(r, q)
        ax.plot(lim, lim, color=INK, lw=1)
        ax.plot(lim, [v * 1.25 for v in lim], color=GREY, lw=0.8, ls=':'); ax.plot(lim, [v * 0.8 for v in lim], color=GREY, lw=0.8, ls=':')
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_title(title); ax.set_xlabel('catalog box volume (cm³)')
        ax.text(0.97, 0.05, f'median error {np.median(a):.1f} %\n90 % of parts within {np.percentile(a, 90):.0f} %',
                transform=ax.transAxes, ha='right', va='bottom', fontsize=8.5, color=INK)
        ax.legend(fontsize=8, loc='upper left')
    axs[0].set_ylabel('predicted volume from C and U (cm³)')
    fig.tight_layout(); fig.savefig(OUT / 'fig_main_pred_vs_ref.png'); plt.close(fig)

    # B. mass from known volume: MPE per approach, Vishay vs TDK
    mk = res['mass_from_known_volume']; names = list(mk)
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    y = np.arange(len(names))
    for j, (m, col) in enumerate((('Vishay', BLUE), ('TDK', ORANGE))):
        vals = [mk[n][m]['mpe_pct'] for n in names]
        ax.barh(y + (j - 0.5) * 0.36, vals, 0.34, color=col, label=f'{m} parts')
        for yy, v in zip(y + (j - 0.5) * 0.36, vals):
            ax.text(v + 0.3, yy, f'{v:.1f} %', va='center', fontsize=7.5, color=INK)
    ax.set_yticks(y); ax.set_yticklabels(names); ax.invert_yaxis()
    ax.set_xlabel('mean absolute percentage error of mass (%)'); ax.grid(axis='y', visible=False)
    ax.set_title('Mass from a known box volume: published density models applied to our parts')
    ax.legend(loc='lower right', fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / 'fig_literature_mass.png'); plt.close(fig)

    # C. volume from C, U: median APE per data set, three approaches
    vol = res['volume_from_C_U']; approaches = list(next(iter(vol.values())))
    labels = ['This project', f'Best constant {gamma_fit:.3f} J/cm³ (fitted in-sample)', '0.1 J/cm³ rule of thumb']
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    x = np.arange(len(vol))
    for j, (a, lab, col) in enumerate(zip(approaches, labels, (BLUE, AQUA, ORANGE))):
        vals = [vol[s][a]['median_ape_pct'] for s in vol]
        ax.bar(x + (j - 1) * 0.27, vals, 0.25, color=col, label=lab)
        for xx, v in zip(x + (j - 1) * 0.27, vals):
            ax.text(xx, v + 1, f'{v:.0f}', ha='center', fontsize=7.5, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([f'{s}\n({vol[s][approaches[0]]["n"]} parts)' for s in vol])
    ax.set_ylabel('median absolute volume error (%)'); ax.grid(axis='x', visible=False)
    ax.set_title('Volume from C and U only: physics equation vs constant energy-density sizing')
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / 'fig_literature_volume.png'); plt.close(fig)

    # D. third manufacturer: predicted vs reference and error vs voltage
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    groups = (('WIMA', 'box', BLUE, 'WIMA DC-LINK MKP 4 (G1)'), ('KEMET', 'box', ORANGE, 'KEMET C4AQ box (G2)'),
              ('KEMET', 'low profile', AQUA, 'KEMET C4AQ low profile (G3)'))
    for m, ct, col, lab in groups:
        rs = [r for r in tm if r['manufacturer'] == m and r['case_type'] == ct]
        ref = np.array([float(r['ref_volume_cm3']) for r in rs]); p = np.array([float(r['pred_volume_primary']) for r in rs])
        u = np.array([float(r['U85_V']) for r in rs])
        ax[0].scatter(ref, p, s=12, color=col, alpha=0.7, linewidths=0, label=f'{lab}, n={len(rs)}')
        jit = {'WIMA': -12, 'KEMET': 12}[m] + (8 if ct == 'low profile' else 0)
        ax[1].scatter(u + jit, (p / ref - 1) * 100, s=12, color=col, alpha=0.6, linewidths=0, label=lab)
    lim = [2, 400]
    ax[0].plot(lim, lim, color=INK, lw=1); ax[0].plot(lim, [v * 1.25 for v in lim], color=GREY, lw=0.8, ls=':')
    ax[0].plot(lim, [v * 0.8 for v in lim], color=GREY, lw=0.8, ls=':')
    ax[0].set_xscale('log'); ax[0].set_yscale('log'); ax[0].set_xlim(lim); ax[0].set_ylim(lim)
    ax[0].set_xlabel('catalog box volume (cm³)'); ax[0].set_ylabel('predicted volume (cm³)')
    ax[0].set_title('Zero-shot on two new manufacturers (dotted: +25 % / −20 %)'); ax[0].legend(fontsize=7.5, loc='upper left')
    ax[1].axhline(0, color=INK, lw=1)
    ax[1].set_xlabel('rated DC voltage at 85 °C (V)'); ax[1].set_ylabel('volume error (%)')
    ax[1].set_title('Error trends with voltage: V* transfers least well')
    fig.tight_layout(); fig.savefig(OUT / 'fig_third_manufacturer.png'); plt.close(fig)

    # E. error summary across all tests (volume), median and 90th percentile
    pm = json.loads((OUT / 'physics_model.json').read_text()); fgj = json.loads((OUT / 'family_generalization.json').read_text())
    tmj = json.loads((OUT / 'third_manufacturer_test.json').read_text())
    gc = fgj['group_correction']
    tests = [('Vishay MKP1848/C, unseen C–U (CV)', pm['development_cv']['electrical_specifications']['volume']['physics']),
             ('Vishay MKP1848S, held-out series', pm['heldout']['sets']['Vishay MKP1848S']['volume']['physics']),
             ('TDK B3277, held-out manufacturer', pm['heldout']['sets']['TDK B3277 families (unique, 85 degC)']['volume']['physics']),
             ('New family of known group (LOFO)', {'median_ape_pct': gc['new_family_in_known_group_leave_one_family_out']['pooled']['volume_median_ape_pct_median_over_families'],
                                                   'p90_ape_pct': gc['new_family_in_known_group_leave_one_family_out']['pooled']['volume_p90_ape_pct_median_over_families']}),
             ('WIMA + KEMET, zero-shot', tmj['sets']['ALL primary']['v1_primary_group'])]
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    y = np.arange(len(tests))
    med = [t[1]['median_ape_pct'] for t in tests]; p90 = [t[1]['p90_ape_pct'] for t in tests]
    ax.hlines(y, med, p90, color='#d0d0d0', lw=3)
    ax.scatter(med, y, s=46, color=BLUE, zorder=3, label='median'); ax.scatter(p90, y, s=46, color=ORANGE, zorder=3, label='90th percentile')
    for yy, a, b in zip(y, med, p90):
        ax.text(a - 0.9, yy, f'{a:.1f}', ha='right', va='center', fontsize=7.5, color=INK)
        ax.text(b + 0.9, yy, f'{b:.1f}', ha='left', va='center', fontsize=7.5, color=INK)
    ax.set_yticks(y); ax.set_yticklabels([t[0] for t in tests]); ax.invert_yaxis(); ax.grid(axis='y', visible=False)
    ax.set_ylim(len(tests) - 0.4, -0.9)
    ax.set_xlim(0, max(p90) * 1.15); ax.set_xlabel('absolute volume error (%)')
    ax.set_title('Volume error of the equation in every test (never on training data)')
    ax.legend(fontsize=8, loc='upper right', ncol=2)
    fig.tight_layout(); fig.savefig(OUT / 'fig_error_summary.png'); plt.close(fig)


if __name__ == '__main__':
    main()
