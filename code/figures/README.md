# Figures and tables

From the distribution root run `python -B figures/all.py`. The five individual scripts can also be run directly. They resolve inputs from their own locations and write PDFs, PNGs, JSON data and an auxiliary LaTeX table in `figures/output`. Use Matplotlib (tested with 3.10.0) and PyMuPDF in addition to the proof dependencies. The final check_style.py checks single-page widths, embedded fonts, size and palette. Remove figures/.cache before rebuilding after changes to imported numerical routines.

| Output (number in the paper) | Script | Data and computation |
|---|---|---|
| fig1 (Figure 1) | fig1.py | Join start in thm1_join/logs/check.txt, main-text interval, horseshoe reference sets summary, both folds, numerical seeds in fig1_start.json and numerical return samples. |
| fig2 (Figure SC4.1 of the supplementary materials) | fig2.py | Initial point A from thm1_stable_gaits/code/pair.py, numerical Q and event integrations by solve_ivp. |
| fig3 (Figure 2) | fig3.py | Main-text rectangle, chart and cut in d4.py, strip.py, pair.py and logs/strip.txt under thm1_stable_gaits. Numerical region sampling. |
| fig4 (Figure 3) | fig4.py | thm2_horseshoe/code/hsets_g028.json, numerical fixed points and the gap. |
| fig6 (Figure 4) and table4.tex (not a table of the paper) | fig6.py | thm4_tangencies/snapshot/snapshot/logs/fold1.npz and fold2.npz, radii from snapshot/code/check.py, numerical manifold arcs for case 1 and derivative bounds transcribed from Table SM2.1 (two tangency rectangles). |

The script numbers are retained for reproducibility. Use fig1.pdf, fig3.pdf, fig4.pdf and fig6.pdf for main-text Figures 1 through 4, respectively, and fig2.pdf for Figure SC4.1 of the supplement. The auxiliary table4.tex is unrelated to main-text Table 3.

style.py reads proof inputs relative to the distribution root and fig1_start.json beside the script. For Figure 1, branches.py computes numerical curves of periods 2, 4 and 8. The first four estimated slopes and two starting states are in fig1_start.json. The two higher estimates are constants in style.py, which extrapolates the limit. These numerical curves, samples and estimates are illustrations only.
