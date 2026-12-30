# Passive walker computational certificates

Run commands from this directory in a disposable copy. First run `python -B verify_manifest.py` on the untouched distribution. Each target X means `python -B run.py X`. Stop on unexpected nonzero exits. The paper supplies the analytical arguments. Times are approximate wall seconds from separate runs unless marked CPU.

See Section 9 and Table 5 of the main text and Section SM3.1 of the supplement. The table lists dependencies. Run `strata` and `prefix` first on the supplied archives. Then run the remaining targets from left to right. Shared targets need only one run.

**`fresh` (not timed).** Run `python -B run.py fresh` to rebuild the extended cover in an empty temporary workspace under the distribution root and run link there on that new model. The shipped model is read only for comparison. The final line reports status, array equality (names, dtypes, shapes and values, ignoring ZIP metadata) and elapsed seconds. A mismatch or failed stage exits nonzero. Temporary files are removed. This repeats only the extended cover. It does not replace `isolation`. Standalone `link` and `thm2` use the shipped model.

| Conclusion | Required computations | Seconds | What is computed |
|---|---|---:|---|
| Theorem 1 in the introduction (Theorem 6.15 and Corollaries 6.16 and 6.17) | **thm1, isolation, link, sets, reverse, strata, prefix** | 35.10 + 53.00 + 6.95 + 498 + 13.88 + 10.55 (internal) + 15.1 | Add reverse inclusion, strata and prefix checks to the next row. The values G(q) in Table 3 are not computed by these targets; `python -B run.py counts` recomputes them (2.2 + 5.3 s). |
| Theorem 2 in the introduction (Theorem 7.1), attracting gaits on [0.0165,0.028] | **thm1, isolation, link, sets** | 35.10 + 53.00 + 6.95 + 498 | Build the map. Check the strip, cyclic cells, derivative bound and left cycle. Verify isolation and the strike angle. Check the right interface and rebuild the h-set certificates. |
| Theorem 5.1, horseshoe and both inclusions | **thm2** | link 6.95, sets 498, gap 53, reverse 13.88 | Runs link, sets, gap and reverse. Reuses the extended map and h-set coordinates. Both summaries must report ALL_VERIFIED with zero unresolved boxes. |
| Strike angle and isolation (Lemma 2.2, Proposition B.2 and Proposition SM3.2) | **isolation** | 53.00 | Fresh covers and full-orbit pruning. The two grids have minimum distances [19,7,41,7] and [85,32,141,12] in cells from the lower x, lower r, upper x and upper r sides. |

`isolation_long/contact_check_angle.py` enforces `0.0707 < b < 0.4122`. For 2059 and 2061 models, `isolation_long/replay/logs/angle.txt` reports `[0.070731,0.391384]` and `[0.131548,0.412119]`, respectively. Rounding these outer extremes outward gives the bounds `0.0707 < b < 0.4122` in Lemma 2.2. For the angle check alone run `python -B ../contact_check_angle.py` from `isolation_long/replay`. The old integrator outputs in `isolation_long/logs` are **historical, not evidence**. Two L components of the 2057-model cover exceed the gradient limit of 0.056 (maximum 0.05914581581378756). The angle test alone cannot establish this limit.

The final strike slope must be finite and positive before residual division, and the resulting radius must be finite and nonnegative before use. Additional checks cover model widths and remainders, exact rational endpoint coverage for link and the 0.004 grid point, and the range and cubic power of v in d4.

The Taylor kernels scan every entry of Y before the tail estimate. A failed model cannot enter a certificate: adaptive callers must cover it by successful children. The grid routines check the scaled endpoints before integer conversion and clipping. For the 1e-12 value allowance, pack (including c4), c2 on reload and link on selection bound G = sum(total degree times absolute coefficient) for both map components. Each product and addition is rounded up with nextafter. The maximum upper bounds printed on stderr are 0.054742562048289006 and 0.0551371929253089 for the two replay covers, and 0.0551371929253089 for link. G must be below 0.056, so the coordinate contribution is below 2e-15. Reverse uses interval arithmetic directly.

`thm1` stops before the right-end check. A full `thm2` run also covers `link`, `sets` and `reverse`. Keep `isolation` for both introductory theorems. The sets and gap times are from the archived rerun below, with four workers, the most the driver uses. Earlier runs with 12 workers took 224 s and 24 s. The `sample` target checks one gap box.

`thm1_stable_gaits/supplement.pdf` is a copy of the supplementary material of the paper. The rounding account of the programs is in Appendix B.5 of the article. No program reads this file.

Two different programs are called grid.py. The copy in `thm1_stable_gaits/code` evaluates the models of the attracting region; the copies in `isolation_long/code` and `thm2_horseshoe/code` are identical to each other and evaluate the models of the long slope range.

## Inputs, diagnostics and replay

Tested on Windows x64 with Python 3.13.5, NumPy 2.1.3, Numba 0.61.0, SciPy 1.15.3, python-flint 0.9.0 and mpmath 1.3.0. Use IEEE binary64 round-to-nearest without fastmath. Keep assertions enabled. The driver sets UTF-8, single-threaded numerical libraries and a fresh Numba cache. Use a fresh cache for direct calls too, particularly after editing rj.py. Keep reference and snapshot directories. Generated logs and timings change on replay. The manifest contains relative file name, source description, SHA-256 and status. It excludes itself. To check unchanged files against a second copy, pass its root to `verify_manifest.py`.

* `thm1_stable_gaits/logs` contains build (1053 boxes), d4 (maximum below 0.685), d5, pair and strip. Keep map.npz for the archived join check.
* The standalone `reverse` uses the matching v2_sets.jsonl and v2_sets_summary.json. It checks 24037 boxes, 13134 with successors and 7174 relevant parts, none outside the interior. Keep the summary with its data.

### Archived join checks (not cited in the paper)

Run `thm1` before `join` (22.52 s for join). The scripts in `thm1_join` import tm.py and grid.py from `thm1_stable_gaits/code`.

* `thm1_join/logs/left_end.txt` ends in PASS. Its determinant rows are p and Q. In check.txt the order is the two points of O, p, Q. Both compute det(I - D(P squared)) using two independent derivative enclosures. The right graph regenerates the selected models using the stored tiling.
* After both runs, use `python -B thm1_stable_gaits/compare_logs.py`. All six numerical logs should say MATCH. The historical versions.txt records earlier source hashes. Expect exit 1 for hash differences in d4, d5, grid, pair, strip and tm. To compare all seven logs with a pristine copy instead, pass its root as the argument.
* Run `python -B checks/reimpl_thm1/strictJoin.py` (about 75 s) for the independent archived check. See `checks/reimpl_thm1/strictJoin.txt`. Add `--negative` to test the reversed index. Expect an AssertionError.
* `isolation_long/endpoint_004` encloses a stable fixed point and a saddle fixed point of the step map at slope 0.004 (see its logs/proof.txt). `isolation_long/link_c3` continues the saddle fixed point from slope 0.028 to 0.004 (see c3b.txt). Both belong to the same archived join checks. No statement of the paper uses them, and `run.py` has no target for them.

**Program file shared with another manuscript.** `pw_rig.py` (interval integration), in `isolation_long/endpoint_004/snapshot/p4code`, is byte for byte the same as in the programs of the author's manuscript on the first two period doublings of this walker, cited in Section 1 of the paper. It is used only by the archived check at slope 0.004. The programs for Theorems 1 and 2 of the introduction do not import it.

## Prefix bounds and strata

See Lemmas 6.20 and 6.23 (Appendices D.1 and D.2, Section SM3.2) and Lemma 6.26 and Table 4 (Appendix D.3, Section SM3.3). Table 3 gives F(q).

Run these targets on the supplied archives before regenerating models. Each command below starts at the distribution root. Archived outputs are in the corresponding `reference/` folders. The prefix log uses the current paths for both recompute commands. New outputs go to `logs/` in the target folder, except that the first strata program writes directly to `strata/`. Times below are wall seconds, including startup unless specified. The programs of these targets run one after the other, each with one worker process.

| Command | Seconds | Programs, inputs and checks |
|---|---:|---|
| python -B run.py prefix | 15.1 (all five stages) | `arcs_prefix/verify.py` runs all five stages described below and writes `arcs_prefix/logs/verify.txt`. Look for ALL STEPS AS EXPECTED. |
| python -B run.py strata | 10.55 internal | `strata/e1.py` reads `thm1_stable_gaits/logs/map.npz`, verifies the left endpoint and the three determinant bounds, and computes F(q) for q = 2 through 20. See the final pass record in `strata/run.log`. |
| python -B run.py recheck | 111.09 + 0.32 + 16.56 | In `checks/strata`, `check.py` recomputes the graph and class bounds in Arb and writes the sample list. `count.py` imports check and recomputes F(q) by state counts and divisor inversion. `spot.py` reads the new points and uses `thm2_horseshoe/code/rig.py`. Outputs are graph.log, points.txt, count.log and spot.log. |
| python -B run.py counts | 2.2 + 5.3 | `checks/necklaces/count_check.py` uses NumPy and no data files. It enumerates binary words through q = 20 and checks primitive necklace counts, F(q), block constructions and inequalities. Its output is `logs/output.txt` (archived copy `reference/output.txt`). `checks/necklaces/count_patterns.py` was written separately and uses only the standard library. It counts the necklaces of the rows ell(q), G(q) and F(q) of Table 3 for q = 2 to 20 by Lyndon words and by running through all binary words. Its output is `logs/patterns.txt`. This finite check does not establish the general counting lemma. |
| python -B run.py direct-part | 230 | Runs a part of the programs in `checks/reimpl_strata`, which do not read `map.npz`: sample tests, left end and last slice. Compares them with `reference/`. See below. |
| python -B run.py direct | about 35 CPU minutes, not rerun in full in this form | The whole of that computation. Not needed for any other target. |

**Prefix stages.** The times in this paragraph are those of the single stages. At slope 0.028, `cells.py` (10.79 s) reruns the interface in a temporary directory using `thm2_horseshoe/logs/ext_c2.npz` and checks all 7388 retained cells against `link.npz` in the same folder. It calls `link.py 4 3 link`. The programs do not read the arguments 4 and 3: the degree (4) and the number of variables (3) of the Taylor models are fixed in `tm.py`, and these arguments do not set a number of processes either. `check.py` (1.10 s) uses the rebuilt cells, the extended models and `thm2_horseshoe/code/hsets_g028.json` for twelve Arb inequalities. The optional bookkeeping check uses `arcs_prefix/orbits.csv`. The wrong seam must fail (0.76 s). The separate outward-rounded computation (1.20 s) uses only `checks/reimpl_horseshoe/logs/map.npy`. Run it alone with `python -B checks/prefix/recompute.py`. Its negative control adds `--negative` and must fail (1.16 s).

**Scope of the strata checks.** The programs of the targets `strata` and `recheck` use the same Taylor model archive, `thm1_stable_gaits/logs/map.npz`, with SHA-256 `af58e0e871c6182fcd3e4b697450cedcaac1672c49d5b98013098800e997a234`. The second implementation independently integrates only 70 points (20 removed, 20 retained and 10 per determinant class), checking both values and six partial derivatives. It does not independently regenerate the model archive. The target `direct` does without it.

**Rebuilding map.npz.** In a separate copy of this archive, `thm1_stable_gaits/code/build.py` rebuilt `map.npz` in 41 s. The new file has the same SHA-256 as the supplied one, given above, and its five arrays agree entry by entry. This was tried on one computer only, with the software versions listed above.

 Use the driver to create the logs directory before running individual stages.

On Windows, `strata\run.cmd` runs the first program and checks three expected assertion failures (hash, H2 and limit, 29.52 s total, see tests.log). For the second program run `python -B checks/strata/check.py bad-index` (0.31 s) and `python -B checks/strata/check.py bad-cap` (4.55 s). Each must exit 1 with an AssertionError. The reference logs use package-relative paths and English shell messages.

### Lemmas 6.20 and 6.23 without map.npz (Appendix D.1.5, Section SM3.2.1)

The programs in `checks/reimpl_strata/code` integrate the equations anew for every cell. The left end (called Proposition L in the output) uses the grids 64, 128, 256. The determinant bounds (Proposition A) use 48 slices that cover [0.0165,0.028] and the grids 32 to 256. The largest bounds are 0.40954, 1.02058 and 1.86395 (rounded up) for the classes 0, 10 and 11, against 0.410, 1.030 and 1.880.

* **What it shows.** These programs take the classification of the periodic orbits in Lemma 4.6 as a premise: p and O are the only periodic orbits contained in W at the left end. They do not check it. The programs `strictE.py` and `strictE_alt.py` in `checks/reimpl_thm1` supply it, also without `map.npz`; the argument is at the end of Section SM1. So the two sets of programs together repeat the cell computations for the two lemmas without `map.npz`. They share one integrator, so both depend on the condition in the next item. The bounds in items 1 to 5 of Lemma 4.6 are verified only by the primary program, which reads `map.npz`.
* **What is shared.** The equations, chart, criteria and determinant formula are those of the other programs. `rj.py`, `maps.py`, `fl.py`, `cellmap.py`, `strictCD.py` and `t2.py` are identical to the files in `checks/reimpl_thm1`, and `strictS1_arb.py` is identical to the file in `checks/reimpl_arb`. The cells are integrated by `runB` in `cellB.py` (called from `numeric.py`), which follows `run` in `rj.py` and also stops if two enclosures to be intersected are disjoint; see `monitor.diff`. The result is conditional on the paddings of this integrator, which were tested at sample points and not proved sufficient separately, and on binary64 rounding to nearest.
* **Running.** Windows only, because the driver measures CPU time with Windows calls, and with exactly the versions listed above (`worker.py` asserts them). One process at a time, below normal priority. The archived run took 3270 CPU seconds: compilation 78, sample tests 38, left end 75, slices 1688, repeated runs with a fresh cache 173, ball arithmetic 1200, small samples and summaries 20. It was made on a computer with other work running. `direct` omits the ball arithmetic. An interrupted run is resumed by the same command. It refuses to resume if a program has changed; then delete `checks/reimpl_strata/out`. The driver has limits on CPU time. If one is reached, the summary says NOT PASSED.
* **Output.** `out/summary.txt` must contain `Proposition L PASS` and `Proposition A PASS`. These lines are derived from the stored data: cover of the slope interval, no failed or undecided cell, the three bounds, and an empty set H3 at the last level. After `direct-part` the summary says NOT PASSED, since most slices are missing; the result of that target is the line ALL EQUAL TO REFERENCE in `logs/compare.txt`.
* **Archived data.** `reference/` holds the results of the archived run: `summary.txt`, `samples.txt` (sample tests), `left.json`, `control.json`, `determinant.jsonl` (one record per slice), and in `rows.sha256` one hash for the enclosures of each of the 195 levels. The enclosures themselves (212656 cells, 167 MB with all intermediate files) are not included; `direct` writes them to `out/state`. The archived run was made with the same numerical code. Labels, file names and comments have been translated since, and the summary, the resumption test and the driver were changed.
* **Tests of this version.** `direct-part` was run from an empty state (220 CPU seconds). It reproduced the sample tests, the left end and slice 48 bit for bit. `direct` was run only on the stored state of the archived run, where it recomputes the summary.
* **Recheck.** The scripts in `recheck/` were written separately. They read the stored enclosures, parameter boxes, kept cell indices, counts and bounds from `out/state`, and check the indices level by level. After `direct`, run each with `python -B` in `checks/reimpl_strata/recheck`. `cover_graph.py` (10 CPU seconds) forms the graphs, the deletion and the sets H again. `exact_edges.py` (14) verifies the 1458278 dropped edges in integers. `bounds.py` (10) recomputes the bounds of the 48287 cyclic cells of the last levels in ball arithmetic. `row_order.py` (140) recomputes 2044 rows bit for bit and tests the order of all rows; `row_order.py L 48` (9) works after `direct-part`. `shift_control.py` (56) needs no stored state: an error of 0.01 in one cell must be detected, 25 of 25. `center_values.py` (31) is a sample at 300 cell centers. The outputs are in `recheck/logs`. `row_order.txt` is the original output with translated labels; the others are from the scripts here.
* **Ball arithmetic, no confirmation.** `python -B code/run.py arb` in `checks/reimpl_strata` (after `direct`, about 20 CPU minutes) treats the 300 cells with the largest bounds and the last cells of the left end in Arb. None of the 300 cells is decided, because these enclosures are too wide (`reference/ball_cells.jsonl`), and six cells remain in H3. This is no evidence for the bounds.

## Exploratory floating-point calculations

None of these calculations is used in any proof.

**Rule (a), period 4.** `exploration/rule_a` computes the orbit of period 4 with word 0001 at slope 0.028 and the sign of theta at the first zero of h on each of its four steps. It has no `run.py` target. In that directory run `python -B taylor_search.py` (52 s, writes orbits_A.json), then `python -B verify_BC.py` (22 s) and `python -B check_formula.py`. They use NumPy, SciPy, Numba and mpmath. log_A.txt and log_BC.txt are the outputs of the first two. The subdirectory `second` holds a separately written C# program (w.cs, run.ps1) and its table right.csv of points at slope 0.028. It is kept as a record: it expects the directory layout in which it was first run.

The next two calculations use NumPy, SciPy and `arcs_prefix/orbits.csv`. Each writes log.txt and tables under its own logs directory.

* `python -B run.py windows` (11.39 s) runs `exploration/windows/scan.py` to continue periodic orbits, estimate stability windows and check candidate endpoints. See windows.csv.
* `python -B run.py slope` (84.16 s) runs `exploration/slope/run.py`. It reuses parts of the window scan source and the supplied `exploration/windows/reference/windows.csv`. It tracks first loss of stability, examines candidate sinks (sinks.py), estimates grid margins and computational costs (grid.py), and summarizes first_loss.csv and margins.csv (summary.py). These are stages of one command. The window scan need not be run first.

## Independent checks

| Command | Time | Scope |
|---|---:|---|
| `AB`, `E` | 21.21, 60.28 s | Rebuild adaptive inequalities and the endpoint SCC check. |
| `CD`, `CD0685` | 925, 4524 CPU s historical | Rebuild 33 slabs each with determinant thresholds 1 and 0.685 respectively. Archived strictCD.txt and strictCD_0685.txt both report zero unresolved slabs. Their labels were translated into English. |
| `interface` | 70.65 s | Rebuild 3432 models, graph and covering, dominance and injectivity checks at 0.028 plus or minus 1e-16 only. |
| `archived` | under 1 s | Check both saved slab logs and the independent C++ isolation logs, including all eight positive B margins. |

Section 9 and Section SM1 (Table SM1.1) describe these independent checks. Keep assertions enabled. Look for PASS. Run the first two commands from `checks/reimpl_thm1` and the last from the distribution root.

| Command | Archived log | Check |
|---|---|---|
| `python -B strictS0.py` | `logs/S0.txt` | (S0), about 2 s. The strip stays inside R throughout J. The minimum clearance exceeds 0.01445547 at the lower side. |
| `python -B strictE_alt.py` | `logs/E_alt.txt` | Left-end alternation, about 50 s. For each of the two clusters (51 and 49 cells), the x-ranges of the cluster and its image are separated by more than 0.0142. With `strictE.py` (group `E`) this gives the classification and hyperbolicity of the periodic orbits in Lemma 4.6, not its items 1 to 5 and not the location of the period-two orbit in the boxes B_1 and B_2 of the lemma; see the end of Section SM1. |
| `python -B checks/reimpl_arb/strictS1_arb.py` | `checks/reimpl_arb/strictS1_arb.txt` | Edge inequalities of (S1) with an integration written in Arb, about 41 s, three worker processes. It covers only slopes from 0.0165 to 0.01665 and t from -0.0045 to -0.0039, not the whole of (S1). |

Add `--negative` to `strictS1_arb.py` to test a false inequality. Expect an AssertionError. See `checks/reimpl_arb/strictS1_arb_neg.txt`.

`checks/reimpl_thm1` also holds four programs that are not part of any proof, with their logs. They are the sources of the sampled and floating-point numbers quoted beside the rigorous margins in Table SM1.1, and of the comparison with a second integrator.

| Program | Log | Content |
|---|---|---|
| t2.py | logs/soundness.log | First line: containment test of the interval map. 300 random parameter boxes (seed 5), 12 points in each and 7 quantities per point: 25200 tests, 0 violations, 0 boxes without an enclosure. A test counts as passed if the floating-point value lies in the enclosure widened by 1e-8 for the determinant and by 1e-10 for the other six quantities. The other lines record box sizes and remainders. |
| crosscheck.py | logs/crosscheck.log | First line: largest difference, 2.13e-14, between the floating-point map of fl.py and SciPy DOP853 at 150 random points (seed 11). |
| floatAB.py | logs/floatAB.log | Floating-point search for the smallest margins of the conditions on the edges (A) and on the inner block (B). |
| floatCD.py | logs/floatCD.log | Floating-point search over the periodic orbits in R of period up to 16 at 14 slopes: distance to the boundary of R, largest u(P) over orbit points with abs(r - 0.05) < 0.003 (not exactly at the cut), margin at the entry, largest absolute determinant on W-type orbits. Usage: `python -B floatCD.py NMAX CAP SLOPE ...`, five worker processes. The run took 254 to 349 CPU seconds per slope (mean 301 s). NMAX is the largest period. CAP is the largest number of two-letter cyclic words tried per period; if there are more, a random subset of CAP words is used. The log was made with NMAX = 16 and the slopes 0.0165, 0.0175, 0.0185, 0.0195, 0.0205, 0.0212, 0.0218, 0.022, 0.0222, 0.0226, 0.0232, 0.0245, 0.0262, 0.028. The value of CAP was not recorded. There are at most 4080 words per period up to 16, so any CAP of at least 4080 tries all of them. |

The four logs now use English labels and UTF-8. The numerical fields are unchanged. In floatAB.log and floatCD.log, margins are numerical estimates. For nonempty samples, floatCD.log reports maxima for u(P) near the cut and for the absolute determinant on W-type orbits. The other margins and distances in the two logs are sample minima. In floatCD.log, -9 for the near-cut maximum and 9 for the entry margin or the minimum excursion outside R indicate that no qualifying sample was found. They were produced with the first version of the library files fl.py, rj.py, maps.py and cellmap.py. The copies here contain the same code; only comments and printed labels were translated. strictE.py has two checks that the first version did not have (the norm must be finite and below 1, the radius finite and nonnegative), and E.txt is from the version here.

On Windows, open an x64 Native Tools Command Prompt for VS 2022 Build Tools. Make sure `cl.exe` is on PATH. From `checks/reimpl_isolation`, run `code\build.cmd` (C++17, /fp:strict). Then run `code\proof.exe` and `code\proof.exe i` for each integer i from 0 through 7 (about 221 s historically). See [figure instructions](figures/README.md) for numerical illustrations.

## Example for the criterion

`python -B checks/example/example_check.py` (about 5 s, standard library only) tests in floating point the example of Section SM2 of the supplement and counts its necklaces for q up to 13. Its last line must be ALL CHECKS AS EXPECTED. The archived output is `checks/example/reference/output.txt`. The proof of the example is written out in the supplement and does not use this program.

## Archived full horseshoe rerun, 2026-12-18

`python -B run.py thm2` was run in full on the supplied horseshoe code with 4 worker processes: link 7 s, sets 498 s, gap 53 s, reverse 13 s. Apart from timings and the order of the lines in v2_sets.jsonl, the results agree with the earlier ones: 24037 and 2927 boxes, none unresolved. The logs in `thm2_horseshoe/logs` are from this run.

`historical_logs` holds the sources of some exploratory numbers quoted in the supplementary materials. They are not used in any proof. In its folder contact, `contact_check.txt` is the output of `isolation_long/contact_check.py`, to be run from `isolation_long` (about 45 s, floating point except part A); parts C and D supply items 3 and 4 of Section SC3. Part B used superseded models.
