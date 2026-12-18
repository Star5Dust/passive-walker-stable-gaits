# Figures and tables

From the distribution root run `python -B figures/all.py` (about 19 s). The six individual scripts can also be run directly. They resolve inputs from their own locations and write PDFs, PNGs, JSON data and LaTeX tables in `figures/output`. Use Matplotlib (tested with 3.10.0) and PyMuPDF in addition to the proof dependencies. The final check_style.py checks single-page widths, embedded fonts, size and palette. Remove figures/.cache before rebuilding after changes to imported numerical routines.

| Output (number in the paper) | Script | Data and computation |
|---|---|---|
| fig1 (Figure 1) | fig1.py | Join start in thm1_join/logs/check.txt, main-text interval, horseshoe reference sets summary, both folds, critical data below and numerical return samples. |
| fig2 (Figure SC5.1 of the supplementary materials) | fig2.py | Initial point A from thm1_stable_gaits/code/pair.py, numerical Q and event integrations by solve_ivp. |
| fig3 (Figure 2) | fig3.py | Main-text rectangle, chart and cut in d4.py, strip.py, pair.py and logs/strip.txt under thm1_stable_gaits. Numerical region sampling. |
| fig4 (Figure 3) | fig4.py | thm2_horseshoe/code/hsets_g028.json, numerical fixed points and the gap. |
| fig5 (Figure 4) and table3.tex (Table 3) | fig5.py | Critical slopes, branches.py and the period-four and period-eight seeds in thm3_branches/paper2. A centered difference of the eight-step return gives the trace and determinant for the inset. |
| fig6 (Figure 5) and table4.tex (not a table of the paper) | fig6.py | thm4_tangencies/snapshot/snapshot/logs/fold1.npz and fold2.npz, radii from snapshot/code/check.py, numerical manifold arcs for case 1 and derivative bounds transcribed from the supplement (two tangency rectangles). |

File numbers are those of the scripts and differ from the figure numbers of the paper. The paper reads the PDFs and table3.tex from a folder `figures` beside its TeX files; copy them there from `figures/output`. style.py shares the numerical map and data readers. The first three critical slopes come from paper1/runs/crit_output.txt, crit2_output.txt and paper2/runs/crit4_output.txt. The fourth comes from the crossing checker under thm3_branches. The original tracking log and path CSV are absent. The two higher flips use the supplement's floating-point values 0.018287271820 and 0.018292085731. The plotted eight-cycle path is recomputed at 45 slopes, checked for closure and the terminal flip, and saved in fig5_data.json. Plots and extrapolation are illustrations only.
