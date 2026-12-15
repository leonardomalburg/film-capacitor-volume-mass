# How a boxed film capacitor is built

These notes explain the physical picture behind the equation in the README. The material values are examples from manufacturers and suppliers. None of them were measured on the parts in this project.

## Parts and materials

A boxed MKP capacitor is a wound element of metallized polypropylene film inside a five-sided plastic case, sealed or filled with resin, with tinned copper leads.

| Part | Material | Example density (g/cm³) |
|---|---|---:|
| Dielectric | Biaxially oriented polypropylene film, εr ≈ 2.2 | 0.905 (SRF capacitor-grade BOPP) |
| Electrodes | Vacuum-deposited aluminium or zinc, about 10–100 nm thick | negligible mass |
| End contacts | Sprayed zinc or tin on both faces of the winding (schoopage) | about 7 |
| Case | Flame-retardant PBT, often glass-filled | 1.53 (BASF Ultradur B4300 G6) |
| Fill and seal | Epoxy with mineral filler | 1.1–1.8 (supplier range) |
| Leads | Tinned copper wire | 8.9 |

TDK's material data sheet for its boxed MKP families lists typical mass fractions per material class. By that sheet, the polypropylene dielectric is only a modest share of the total mass, and the case and fill make up a large part of it. The figures are class-level, not per part.

## What this means for the model

The film volume follows from the capacitance, C·d²/(ε0·εr), and the film thickness d grows with the rated voltage. Around the winding there is an overhead of case wall, resin and clearance that hardly changes with size. In a small box this overhead takes most of the volume. In the equation it is the term β ≈ 4.5 mm on the side of an equivalent cube. With that value the winding fills about 40 % of the smallest Vishay box (9×19×32 mm) and about 80 % of the largest (65.5×65×57.5 mm).

One might expect small parts to be denser, since the dense case and resin take a larger share of them. The Vishay data does not show this. Mass divided by box volume stays at about 1.07 g/cm³ from 5.5 to 245 cm³, so a single density per family is enough. A version with separate densities for the winding and the overhead could not be told apart from that single density using catalog masses.

## Sources

- TDK, material data sheet for boxed MKP film capacitors (2024): https://www.tdk-electronics.tdk.com/download/3619218/65a5efef726235132449641df977945d/u-spec-epcos-mkp-film-capacitors-boxed-b3202x-2024.pdf
- TDK B32774X/Y/Z…778X/Y/Z datasheet (construction description): https://www.tdk-electronics.tdk.com/inf/20/20/ds/MKP_B32774XYZ_778XYZ.pdf
- Vishay MKP1848C datasheet (construction description): https://www.vishay.com/docs/26015/mkp1848cdclink.pdf
- Valentine, Azarian and Pecht, "Metallized film capacitors used for EMI filtering: A reliability review," Microelectronics Reliability, vol. 92, pp. 123–135, 2019.
- Gnonhoue et al., "Review of Technologies and Materials Used in High-Voltage Film Capacitors," Polymers, vol. 13, 766, 2021: https://pmc.ncbi.nlm.nih.gov/articles/PMC7957665/
- Case-wall examples of 0.5 mm and 1 mm: patents US11791099B2 and US11437190B2.
- Material examples: SRF capacitor-grade BOPP film, BASF Ultradur B4300 G6 data sheet, and Iso-Elektra potting compounds.
