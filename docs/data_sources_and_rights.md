# Data sources, reuse rights and how to rebuild the data

## Decision (15 Dec 2026)

The manufacturers' terms allow reading, analysing and citing their specifications for research. They do **not** allow copying, redistributing or republishing datasheet files, text, tables or diagrams without written permission. The public repository therefore contains:

- **Published:** the code, the closed-form equation and its coefficients, aggregate metrics (`Results/*.json`), figures, and the documentation. Individual values are cited in the text where needed, such as one part's mass or a dimension tolerance.
- **Not published (local only, excluded by `.gitignore`):** `Dataset/`, `Working data/` (except `data_quality_flags.csv`, which cites six values with the reason for excluding them), and all per-part prediction tables, which repeat the catalog values.

Anyone who wants to reproduce the results can rebuild the tables from their own downloaded copies of the documents below, using the layouts in the last section.

| Manufacturer | What the terms say | Source |
|---|---|---|
| TDK | Website content "may not be duplicated, transmitted, distributed or stored, in whole or in part" beyond a non-exclusive right to use the information in the scope the site intends (§3.2, §4.1). Any copy must carry a TDK copyright reference. | https://www.tdk-electronics.tdk.com/en/terms-of-use (checked 15 Dec 2026) |
| Vishay | Terms of use reserve the IP rights and prohibit copying or distributing files without approval. | https://www.vishay.com/doc?91000 (read 15 Dec 2026) |
| KEMET (YAGEO) | Resource-library notices: all rights reserved; documents may not be copied or distributed without authorization. | https://yageogroup.com/SalesResources/ResourceLibrary/article/11868 (read 15 Dec 2026) |
| WIMA | Catalog content (text, drawings, layout) is protected under German copyright law (UrhG). | https://www.wima.de/en/ (read 15 Dec 2026) |

This is a practical reading of the terms, not legal advice. The EU database right (sui generis) can also protect a substantial extraction from a compiled table. That is a second reason not to publish the full tables.

## Source documents

| # | Manufacturer | Document | Used for | URL |
|---:|---|---|---|---|
| 1 | Vishay | MKP1848C DC-Link, doc. 26015 (rev. 09-Aug-2023) | C, U, dimensions, mass (180 rows after exclusion) | https://www.vishay.com/doc?26015 |
| 2 | Vishay | MKP1848 (automotive DC-link), doc. 28164 | C, U, dimensions, mass (148 rows) | https://www.vishay.com/doc?28164 |
| 3 | Vishay | MKP1848S (slim line), doc. 26010 | C, U, dimensions, mass (49 rows) | https://www.vishay.com/doc?26010 |
| 4 | TDK | B32774…778 D/E/G/J/T, high density (2009 data book) | C, U, dimensions | https://www.tdk-electronics.tdk.com/inf/20/20/db/fc_2009/MKP_B32774_778.pdf |
| 5 | TDK | B32774X/Y/Z…778X/Y/Z | C, U, dimensions | https://www.tdk-electronics.tdk.com/inf/20/20/ds/MKP_B32774XYZ_778XYZ.pdf |
| 6 | TDK | B32774H…778H, THB series | C, U, dimensions | https://www.tdk-electronics.tdk.com/inf/20/20/ds/MKP_B32774H_778H.pdf |
| 7 | TDK | B32774M…778M | C, U, dimensions | https://www.tdk-electronics.tdk.com/inf/20/20/ds/MKP_B32774M_778M.pdf |
| 8 | TDK | B3277xP, automotive high temperature (2009 data book) | C, U, dimensions | https://www.tdk-electronics.tdk.com/inf/20/20/db/fc_2009/b3277xp.pdf |
| 9 | TDK | B32674…678 (2009 data book) | C, U, dimensions | https://www.tdk-electronics.tdk.com/inf/20/20/db/fc_2009/MKP_B32674_678.pdf |
| 10 | TDK | Film capacitor weights chart (case weights, ±30 %) | mass of all TDK rows | https://www.tdk-electronics.tdk.com/download/537986/1398cf825a0cfd81d91b1bdad85d085a/pdf-weights.pdf |
| 11 | TDK | Material data sheet, boxed MKP (typical mass fractions) | construction notes only | https://www.tdk-electronics.tdk.com/download/3619218/65a5efef726235132449641df977945d/u-spec-epcos-mkp-film-capacitors-boxed-b3202x-2024.pdf |
| 12 | WIMA | DC-LINK MKP 4 catalog pages (dated 03.26) | C, U, dimensions (316 rows, test only) | https://www.wima.de/wp-content/uploads/media/e_WIMA_DC_Link_MKP_4.pdf |
| 13 | KEMET (YAGEO) | C4AQ datasheet F3114 (6/14/2024) | C, U, dimensions (123 rows, test only) | https://content.kemet.com/datasheets/KEM_F3114_C4AQ.pdf |

The KEMET table was read from a copy hosted at CERN, because kemet.com's certificate had expired at the time: https://sy-dep-epc-lpc.web.cern.ch/components/datasheets/epc-lpc%20(converters)/C4AQ_Film-Capacitor_KEMET.pdf

Published papers are cited, and their published coefficients are used in `literature_comparison.py`. No text or figures from them are reproduced.

## Table layouts the scripts expect

All files are UTF-8 CSV in `Working data/`. Only the listed columns are read, and any others are ignored.

**`film_capacitors_working.csv`** (Vishay, one row per ordering code)
- `series`: one of MKP1848C, MKP1848, MKP1848S.
- `part_number`.
- `capacitance_uF` and `rated_voltage_V`: U_NDC at 85 °C.
- `width_mm`, `height_mm`, `length_mm`: nominal box dimensions.
- `lead_spacing_mm`: 27.5, 37.5 or 52.5.
- `mass_g`: datasheet packaging table. Leave it empty if not given.

**`tdk_dc_link_complete_candidates.csv`** (TDK)
- `series`: one of B3277_D_E_G_J_T, B3277_X_Y_Z, B3277_H, B3277_M, B3277_P, B3267_D_G_J_T.
- `part_number_pattern`.
- `capacitance_uF` and `rated_voltage_VDC`: as printed. D/E/G/J/T prints VR at 70 °C, and the scripts map it to 85 °C.
- `width_mm`, `height_mm`, `length_mm`: maximum box dimensions.
- `case_weight_g`: from the weights chart, matched by product group, lead spacing and box.

**`tdk_electrical_source_audit.csv`**
- `part_number_pattern`.
- `electrical_table_status`: only rows marked `matched` are used, meaning C, U and box were verified against the datasheet PDF text.

**`third_manufacturer_dimensions.csv`** (WIMA and KEMET, test only)
- Rebuilt with `python exploration/extract_third_manufacturer.py <WIMA.pdf> <KEMET_C4AQ.pdf>`.

**`data_quality_flags.csv`** (published)
- Lists parts with `action = exclude`. Every main script reads it.
