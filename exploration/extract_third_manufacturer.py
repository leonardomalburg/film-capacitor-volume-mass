"""Rebuild Working data/third_manufacturer_dimensions.csv from the two datasheet PDFs.

Usage: python exploration/extract_third_manufacturer.py WIMA.pdf KEMET_C4AQ.pdf
  WIMA:  https://www.wima.de/wp-content/uploads/media/e_WIMA_DC_Link_MKP_4.pdf (catalog pages 03.26)
  KEMET: https://content.kemet.com/datasheets/KEM_F3114_C4AQ.pdf (F3114_C4AQ 6/14/2024)
Needs PyMuPDF. WIMA capacitance is decoded from the part number and checked against the printed value;
dimensions are anchored on the lead-pitch column. KEMET rows are read from 'Table 1 - Ratings & Part
Number Reference'; the 70 degC rating is mapped to VOP85 with the section headers.
"""
import csv, re, sys
from pathlib import Path
import pymupdf

ROOT = Path(__file__).resolve().parent.parent
CLEAN = lambda l: re.sub(r'[    ]', ' ', l).strip()
PITCH = {'27.5', '37.5', '52.5', '22.5', '15', '10', '7.5'}


def wima(path):
    pages = [p.get_text() for p in pymupdf.open(path)]
    rows, u70, u85 = [], None, None
    for pi, pg in enumerate(pages):
        buf = []
        for l in map(CLEAN, pg.split('\n')):
            m = re.match(r'(\d+) VDC \(70° C\) / (\d+) VDC \(85° C\)', l)
            if m:
                u70, u85 = int(m[1]), int(m[2]); buf = []; continue
            if l.startswith('DCP4'):
                rows.append((pi + 1, u70, u85, buf[:], l.replace(' ', '').rstrip('_'))); buf = []; continue
            if l:
                buf.append(l)
    out = []
    for pg, u70, u85, b, pn in rows:
        toks = [t for line in b for t in line.split()]
        idx = [i for i, t in enumerate(toks) if t in PITCH]
        cand = [j for j in idx if j + 1 < len(toks) and toks[j + 1] in ('2', '4', '2/4', '4/2')]
        k = cand[0] if cand else idx[0]
        W, H, L = (float(x) for x in toks[k - 3:k])
        d = pn[5:11]; C = int(d[2:5]) / 100 * 10 ** (int(d[1]) - 4)
        printed = next((float(t) for t in reversed(toks[:k - 3]) if re.fullmatch(r'[\d.]+', t)), None)
        if printed is not None and abs(printed - C) > 1e-6:
            raise ValueError(f'capacitance mismatch {pn}: code {C}, printed {printed}')
        out.append(dict(manufacturer='WIMA', series='DC-LINK MKP 4', part_number=pn, case_type='box', capacitance_uF=round(C, 4),
                        rated_voltage_70C_V=u70, rated_voltage_85C_V=u85, width_mm=W, height_mm=H, length_mm=L,
                        lead_spacing_mm=float(toks[k]), pins=toks[k + 1] if k + 1 < len(toks) else '',
                        dimension_basis='catalog dimension (no tolerance stated in table)', mass_g='',
                        source_url='https://www.wima.de/wp-content/uploads/media/e_WIMA_DC_Link_MKP_4.pdf',
                        source_revision='WIMA catalog pages dated 03.26', source_page=f'PDF page {pg}',
                        extraction='PyMuPDF text; C from part-number code, equal to printed value in all rows'))
    return out


def kemet(path):
    lines = [CLEAN(l) for p in pymupdf.open(path) for l in p.get_text().split('\n')]
    out, buf, v70, v85 = [], [], None, None
    for l in lines:
        m = re.match(r'VNDC at 70°C = ([\d,]+) VDC; VOP85 at 85°C = ([\d,]+) VDC', l)
        if m:
            v70, v85 = int(m[1].replace(',', '')), int(m[2].replace(',', '')); buf = []; continue
        if re.fullmatch(r'C4AQ[A-Z0-9]{11}', l):
            C, vdc, T, H, L, S = (float(x.replace(',', '')) for x in buf[:6])
            assert int(vdc) == v70
            out.append(dict(manufacturer='KEMET', series='C4AQ', part_number=l, case_type='low profile' if l[5] == 'L' else 'box',
                            capacitance_uF=C, rated_voltage_70C_V=v70, rated_voltage_85C_V=v85, width_mm=T, height_mm=H, length_mm=L,
                            lead_spacing_mm=S, pins='2' if l[6] == 'U' else '4',
                            dimension_basis='nominal (T x H x L), tolerances in datasheet dimension table', mass_g='',
                            source_url='https://content.kemet.com/datasheets/KEM_F3114_C4AQ.pdf (retrieved via mirror https://sy-dep-epc-lpc.web.cern.ch/components/datasheets/epc-lpc%20(converters)/C4AQ_Film-Capacitor_KEMET.pdf)',
                            source_revision='F3114_C4AQ 6/14/2024', source_page='Table 1 - Ratings & Part Number Reference',
                            extraction='PyMuPDF text; voltage section headers VNDC 70 degC -> VOP85'))
            buf = []; continue
        if v70 and l:
            buf.append(l)
    return out


if __name__ == '__main__':
    rows = wima(sys.argv[1]) + kemet(sys.argv[2])
    with (ROOT / 'Working data' / 'third_manufacturer_dimensions.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(len(rows), 'rows written')
