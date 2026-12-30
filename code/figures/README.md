# Figures and tables

## Current fig1.pdf (Figure 4) and fig_periods.pdf (Figure 1)

From the distribution root (the directory containing figures and exploration), run

```sh
python -B figures/fig_periods.py
python -B figures/check_periods.py
```

Both figures come from fig_periods.py. Each has a PDF, a 300 dpi PNG and a
matching JSON file in figures/output/current/. Run the checker with assertions
enabled. It checks the title and plotted branch segments, enumerates words
independently and checks the reference data, PDF ticks and period-4 window.

Use Python 3 with ReportLab, Pillow, PyMuPDF (import pymupdf) and the Arial
regular and bold fonts (arial.ttf and arialbd.ttf discoverable by Pillow).
Tested with ReportLab 5.1.0, Pillow 11.1.0 and PyMuPDF 2.0.

- figures/fig1_curves.json stores J from the legacy fig1_data.json
  (main.interval) and 14 polylines of 46 points each from the legacy fig1.pdf
  (archived as fig1_old.pdf). The source field retains the original provenance.
  For page width W and height H with origin at top left, the old fig1.py axes
  map horizontal positions 0.10W to 0.741W onto slopes 0.003 to 0.029 and
  vertical positions 0.855H to 0.35H onto state values 0.224 to 0.291.
  The old PDF is unnecessary for redraws. figures/fig1_start.json supplies
  the four numerical flip slopes.
- exploration/slope/reference/log.txt supplies trace zeros and
  exploration/windows/reference/windows.csv supplies the period-4 window.
  The checker also reads exploration/slope/reference/first_loss.csv.
  Tick positions are floating-point calculations, not proofs.

The archived scripts of the older version of fig1 are not included any more.

## Figures 2 and 3 and Figure SC3.1

From the distribution root run `python -B figures/all.py`. The three individual scripts can also be run directly. They resolve inputs from their own locations and write PDFs, PNGs and JSON data in `figures/output`. Use Matplotlib (tested with 3.10.0) and PyMuPDF in addition to the proof dependencies. The figures use the Arial font. The final check_style.py checks single-page widths, embedded fonts, size and palette. Remove figures/.cache before rebuilding after changes to imported numerical routines.

| Output (number in the paper) | Script | Data and computation |
|---|---|---|
| fig2 (Figure SC3.1) | fig2.py | Initial point A from thm1_stable_gaits/code/pair.py, numerical Q and event integrations by solve_ivp. |
| fig3 (Figure 2) | fig3.py | Main-text rectangle, chart and cut in d4.py, strip.py, pair.py and logs/strip.txt under thm1_stable_gaits. Numerical region sampling. |
| fig4 (Figure 3) | fig4.py | thm2_horseshoe/code/hsets_g028.json, numerical fixed points and the gap. |

The script numbers are retained for reproducibility. Use fig3.pdf and fig4.pdf for Figures 2 and 3 of the article, and fig2.pdf for Figure SC3.1 of the supplementary material.

style.py reads proof inputs relative to the distribution root. The numerical curves, samples and estimates are illustrations only.
