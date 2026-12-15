# Film capacitor volume and mass from C and U

Early in a power-electronics design you know the capacitance and voltage you need, but not the part you will buy. This project estimates the box volume and mass of a boxed MKP DC-link film capacitor from those two numbers, plus a construction group.

The model is one equation with four fitted parameters, derived from how film capacitors are built. It was fitted on 886 Vishay and TDK catalog parts and then tested on 438 parts from WIMA and KEMET that it had never seen.

## The equation

```math
x = \left[\, C \left(\frac{V^{*} + U}{1000}\right)^{2} \right]^{1/3}
```

```math
V_\mathrm{box} = k_g \left(\frac{\alpha\, x + \beta}{10}\right)^{3} \qquad m = \rho\, V_\mathrm{box}
```

$C$ is in µF and $U$ is the rated DC voltage at 85 °C in V. $V_\mathrm{box}$ is the box volume W×H×L in cm³ and $m$ is the mass in g. The fitted values are $V^{\ast} = 268$ V, $\alpha = 10.97$ and $\beta = 4.50$ mm. The group factor $k_g$ and the density $\rho$ are in the table below.

The film in a capacitor has volume $C d^2/\varepsilon$, where $d$ is the film thickness. Thicker film is needed for higher voltage, and the model takes $d$ to grow with $V^{\ast} + U$, so $x$ stands for the size of the wound film. $\beta$ is the case, potting and clearance around the winding, which is why small capacitors are mostly overhead. Within a family, mass divided by box volume is almost constant, so mass is a density times the volume.

| Group | $k_g$ | $\rho$ Vishay (g/cm³) | $\rho$ TDK (g/cm³) |
|---|---:|---:|---:|
| G1 Standard industrial DC-link | 1.00 | 1.06 | 1.16 |
| G2 Ruggedized (automotive / humidity THB) | 1.22 | 1.06 | 1.23 |
| G3 Low-profile | 1.07 | 0.79 | 1.03 |
| G4 High-temperature automotive | 1.50 | n/a | 1.20 |
| G5 Older generation | 2.50 | n/a | 1.18 |

The G2 factor comes mainly from the humidity-rated (THB) family. Automotive-qualified parts that are not humidity-rated fitted G1 better.

## Results

None of the numbers below come from parts the model was fitted on.

| Test | Parts | Volume error, median / 90 % | Mass error, median / 90 % |
|---|---:|---:|---:|
| Unseen C–U pairs, Vishay (grouped 5-fold CV) | 328 | 10.1 / 27.8 % | 13.6 / 31.8 % |
| Same test, power-law baseline y = a·C^b·U^c | 328 | 12.3 / 30.2 % | 15.2 / 36.9 % |
| Unseen family of a known group, Vishay + TDK (leave one family out, 7 of 9 families) | 749 | 10.5 / 25.9 % | 13.2 / 31.4 % |
| New manufacturers WIMA + KEMET (zero-shot, nothing refitted) | 438 | 13.6 / 30.7 % | no masses listed |

![Predicted versus catalog volume](Results/fig_main_pred_vs_ref.png)

About half of the Vishay parts share their C–U pair with a part in a different box, mostly because of the lead-pitch options. A perfect lookup by C and U would still miss the worst tenth of parts by about 16 %, so some of the remaining error sits in the catalogs rather than in the model.

## Compared with published approaches

Converter design studies often size film capacitors with a fixed energy density of about 0.1 J/cm³ (Chen, Afridi and Perreault, MIT). For mass, Brooks et al. (IEEE TPEL 2024) fit a density to 92 weighed film capacitors. Both were applied here with their published values, without refitting:

| Task | Published approach | This project |
|---|---:|---:|
| Volume from C and U, median error over the four manufacturers | 19.5–33.6 % (0.1 J/cm³) | 9.6–14.1 % |
| Mass from a known box volume, mean error | 10.1–12.5 % (Brooks power fit) | 6.7–9.9 % (density per family) |

The fixed energy density misses because the energy stored per cm³ of box rises with both voltage and size. $V^{\ast}$ and $\beta$ account for those two trends.

My PhD thesis (Malburg, 2026) used a second-order polynomial in C and U for related Vishay parts. This project replaces it with the four-parameter equation above and evaluates it on grouped and held-out data.

![Volume error: equation versus fixed energy density](Results/fig_literature_volume.png)

## Use it

```
python predict.py 60 800 --group G1 --manufacturer Vishay
python predict.py --demo
```

`predict()` returns volume, mass, the expected error band and a warning when the input is outside the data range.

## How it was built

Catalog C, U, box dimensions and mass were collected from Vishay and TDK datasheets, and every row is traced to its source page. Voltages were set to the 85 °C rating and duplicates were merged. Six Vishay parts with inconsistent listed masses were left out.

Simple baselines came first: the median, a power law, nearest neighbours and two energy-based models. All of them were scored with grouped cross-validation, with folds grouped by C–U pair and, separately, by box, so a test part never shares its specification with the training set. The equation was then fitted by non-negative least squares. It increases with C and U by construction, and each parameter has a physical meaning.

Families were assigned to the groups G1 to G5 from their datasheet descriptions alone, and each family was held out in turn to see how well the group factors carry over. Finally, the frozen equation was run once on WIMA DC-LINK MKP 4 and KEMET C4AQ, with their groups chosen before running.

## Limits

The model covers boxed radial MKP DC-link capacitors from 0.33 to 480 µF and 300 to 1600 V. Its labels are catalog values, not measurements, and the TDK masses come from a case-weight chart that TDK says can be off by about 30 %. Mass has not been tested on new manufacturers, because WIMA and KEMET do not list masses. Manufacturers also scale their parts with voltage a little differently: WIMA parts come out too large at low voltage and too small above 1200 V.

## Repository

```
predict.py                  the equation, error bands and a small CLI
physics_informed_model.py   model fit, grouped cross-validation, held-out series
family_generalization.py    family groups and final coefficients
third_manufacturer_test.py  zero-shot test on WIMA and KEMET
literature_comparison.py    published approaches on the same parts, figures
common.py                   shared helpers
exploration/                earlier baselines and side checks
docs/                       data sources, reuse terms, construction notes
Results/                    metrics (JSON) and figures
```

The datasheet-derived tables are not included. The manufacturers' terms allow analysing and citing specifications but not redistributing datasheet content. `docs/data_sources_and_rights.md` lists the sources and the table layout needed to rebuild them. Run order after rebuilding: `exploration/grouped_evaluation.py`, `exploration/energy_density_baseline.py`, `exploration/energy_refinement.py`, `physics_informed_model.py`, `family_generalization.py`, `third_manufacturer_test.py`, `literature_comparison.py`. Requires NumPy and matplotlib (scikit-learn for `exploration/`).

## References

- N. C. Brooks, J. Zou, S. Coday, T. Ge, N. M. Ellis, R. C. N. Pilawa-Podgurski, "On the Size and Weight of Passive Components: Scaling Trends for High-Density Power Converter Designs," IEEE Trans. Power Electron., vol. 39, no. 7, pp. 8459–8477, 2024, doi:10.1109/TPEL.2024.3365658.
- J. Zou, N. C. Brooks, S. Coday, N. M. Ellis, R. C. N. Pilawa-Podgurski, same title, IEEE COMPEL 2022, doi:10.1109/COMPEL53829.2022.9829957.
- M. Chen, K. K. Afridi, D. J. Perreault, "Stacked Switched Capacitor Energy Buffer Architecture," IEEE Trans. Power Electron., vol. 28, no. 11, 2013, and patent US9374020B2.
- L. Malburg, *Miniaturized Passive EMI Filters for More-Electric Aircraft*, PhD thesis, University of Twente, 2026, doi:10.3990/1.9789036571715.
- Datasheets: Vishay MKP1848C/MKP1848/MKP1848S, TDK B3277x and B3267x series and weight chart, WIMA DC-LINK MKP 4, KEMET C4AQ (full list in `docs/data_sources_and_rights.md`).
