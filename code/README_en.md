# Passive walker computational certificates

Run from this directory in a disposable copy. Verify the untouched distribution first with `python -B verify_manifest.py`. Each short name X below means `python -B run.py X`. Stop on any nonzero exit. Proofs in the paper supply the analytical implications. Times are approximate wall seconds on the replay machine unless marked historical or CPU. They were not all measured in one run: the entries marked historical come from earlier runs, and the last section gives the later full rerun of thm2.

Section 8 and Table 3 of the main text describe the proof checks. The command order below assumes the supplied models are present.

**Rebuilding from scratch.** Run `python -B run.py fresh` to rebuild the extended cover in an empty temporary workspace under the distribution root and run link there on that new model. The shipped model is read only for comparison. The final line reports status, array equality (names, dtypes, shapes and values, ignoring ZIP metadata) and elapsed seconds. A mismatch or failed stage exits nonzero. Temporary files are removed. For Corollary 1.2 run `thm1`, `isolation`, `fresh`, `sets`, `join`. The fresh target repeats the extended cover only and does not replace isolation. Standalone `link` and `thm2` still use the shipped model.

| Conclusion | Required computations | Seconds | What is computed |
|---|---|---:|---|
| Theorem 1.1, attracting gaits on [0.0165,0.028] | **thm1, link, sets** in that order | 35.10 + 6.95 + 224 historical | Build the map and check strip, cyclic cells, derivative bound and left cycle. Recompute the right interface from the stored extended map. Rebuild the h-set certificates (sets stage of thm2). |
| Corollary 1.2, connected set from 0.004 | **thm1, link, sets**, then **isolation, join** | add 53.00 + 22.52 | Rebuild both isolation covers, fixed-point continuation and both endpoint graphs. |
| Theorem 5.1, horseshoe and both inclusions | **thm2** | link 6.95, sets 224 and gap 24 historical, reverse 13.88 | Runs link, sets, gap and reverse. Reuses the extended map and h-set coordinates. Both summaries must report ALL_VERIFIED with zero unresolved boxes. |
| Theorem 7.1, two quadratic tangencies | **thm4** or **audit** | 141 historical or 13.65 | thm4 regenerates jets. audit uses stored jets. Both check sections 38 and 70, events, nontriviality, and the inclusion of the period-one saddle in L_gamma (p1_in_L_check, Lemma SM2.2). |
| Strike angle and isolation | **isolation** | 53.00 | Fresh covers and full-orbit pruning. The two grids have minimum distances [19,7,41,7] and [85,32,141,12] in cells from the lower x, lower r, upper x and upper r sides. The 2059 and 2061 models give 0.07 < b < 0.78. |

The manuscript uses the 2059 and 2061 models in `isolation_long/replay/logs`. For the angle check alone run `python -B ../contact_check_angle.py` from `isolation_long/replay`. The old integrator outputs in `isolation_long/logs` are **historical, not evidence**. Two L components of the 2057-model cover exceed the gradient limit of 0.056 (maximum 0.05914581581378756). The angle test alone cannot establish this limit.

In `thm4_tangencies/snapshot/code/nontrivial.py` the period-two R1 calculation now checks that the second denominator is positive before division. The manifest marks this source as modified. The stored jets and reference outputs remain the comparison targets.

The final strike slope must be finite and positive before residual division, and the resulting radius must be finite and nonnegative before use. Additional checks cover model widths and remainders, exact rational endpoint coverage for link and the 0.004 grid point, and the range and cubic power of v in d4.

The Taylor kernels scan every entry of Y before the tail estimate. A failed model cannot enter a certificate: adaptive callers must cover it by successful children. The grid routines check the scaled endpoints before integer conversion and clipping. For the 1e-12 value allowance, pack (including c4), c2 on reload and link on selection bound G = sum(total degree times absolute coefficient) for both map components. Each product and addition is rounded up with nextafter. The maximum upper bounds printed on stderr are 0.054742562048289006 and 0.0551371929253089 for the two replay covers, and 0.0551371929253089 for link. G must be below 0.056, so the coordinate contribution is below 2e-15. Reverse uses interval arithmetic directly.

The five stages of `thm1` alone stop before the right-end verification. If running `thm2` after `thm1`, its link and sets stages already cover those requirements. The extra gap and reverse stages concern the horseshoe. The full sets and gap timings are from 12 workers. The driver uses at most four workers; the last section gives the times of a full rerun with four workers. The `sample` target checks one gap box only.

Two different programs are called grid.py. The copy in `thm1_stable_gaits/code` evaluates the models of the attracting region; the copies in `isolation_long/code` and `thm2_horseshoe/code` are identical to each other and evaluate the models of the long slope range. `thm1_join` has no copy of tm.py or grid.py: its programs import both from `thm1_stable_gaits/code`.

## Inputs, diagnostics and replay

Tested on Windows x64 with Python 3.13.5, NumPy 2.1.3, Numba 0.61.0, SciPy 1.15.3, python-flint 0.9.0 and mpmath 1.3.0. Use IEEE binary64 round-to-nearest without fastmath. Keep assertions enabled. The driver sets UTF-8, single-threaded numerical libraries and a fresh Numba cache. Use a fresh cache for direct calls too, particularly after editing rj.py. Keep reference and snapshot directories. Generated logs and timings change on replay. The manifest contains relative file name, provenance path where known, SHA-256 and status. It excludes itself.

* `thm1_stable_gaits/logs` contains build (1053 boxes), d4 (maximum below 0.685), d5, pair and strip. Preserve map.npz for join. Run `python -B thm1_stable_gaits/compare_logs.py` after thm1 and join to compare seven reference logs ignoring timings. The historical versions.txt records the original sources. This diagnostic exits 1 with a hash-only diff for d4, d5, grid, pair, strip and tm. All six numerical logs should say MATCH. Use verify_manifest.py on the untouched distribution to check the revised sources.
* `thm1_join/logs/left_end.txt` ends in PASS. Its determinant rows are p and Q. In check.txt the order is the two points of O, p, Q. Both compute det(I - D(P squared)) using two independent derivative enclosures. The right graph regenerates the selected models using the stored tiling.
* The standalone `reverse` uses the matching v2_sets.jsonl and v2_sets_summary.json. It checks 24037 boxes, 13134 with successors and 7174 relevant parts, none outside the interior. Keep the summary with its data.
* Keep the two jets in thm4_tangencies/replay/logs for audit. See its audit.txt for the two corrected sections and final PASS.

## Independent checks

| Command | Time | Scope |
|---|---:|---|
| `AB`, `E` | 21.21, 60.28 s | Rebuild adaptive inequalities and the endpoint SCC check. |
| `CD`, `CD0685` | 925, 4524 CPU s historical | Rebuild 33 slabs each with determinant thresholds 1 and 0.685 respectively. Archived strictCD.txt and strictCD_0685.txt both report zero unresolved slabs. Their labels were translated into English. |
| `interface` | 70.65 s | Rebuild 3432 models, graph and covering, dominance and injectivity checks at 0.028 plus or minus 1e-16 only. |
| `archived` | under 1 s | Check both saved slab logs and the independent C++ isolation logs, including all eight positive B margins. |

For the additional independent checks in Section 8 and Section SM3.9 (Table SM3.2), run these commands with assertions enabled. All should print PASS. The first two run from `checks/reimpl_thm1`, the other two from the top directory.

| Command | Archived log | Check |
|---|---|---|
| `python -B strictS0.py` | `logs/S0.txt` | (S0), about 2 s. The strip stays inside R throughout J. The minimum clearance exceeds 0.01445547 at the lower side. |
| `python -B strictE_alt.py` | `logs/E_alt.txt` | Left-end alternation, about 50 s. For each of the two clusters (51 and 49 cells), the x-ranges of the cluster and its image are separated by more than 0.0142. |
| `python -B checks/reimpl_thm1/strictJoin.py` | `checks/reimpl_thm1/strictJoin.txt` | Lemma 6.1 as used in Corollary 1.2, about 75 s: the curve of fixed points, its two ends, the attracting left end, the fixed points of the second iterate at both end slopes and the signs of their determinants. It uses maps.py and rj.py of this folder. It does not repeat (J1) or Lemma 4.6. |
| `python -B checks/reimpl_arb/strictS1_arb.py` | `checks/reimpl_arb/strictS1_arb.txt` | Edge inequalities of (S1) with an integration written in Arb, about 41 s, three worker processes. It covers only slopes from 0.0165 to 0.01665 and t from -0.0045 to -0.0039, not the whole of (S1). |

With `--negative` each of these two programs tests a deliberately false inequality and must stop with an AssertionError (archived output in the files ending in `_neg.txt`).

`checks/reimpl_thm1` also holds four programs that are not part of any proof, with their logs. They are the sources of the sampled and floating-point numbers quoted beside the rigorous margins in Table SM3.2, and of the comparison with a second integrator.

| Program | Log | Content |
|---|---|---|
| t2.py | logs/soundness.log | First line: containment test of the interval map. 300 random parameter boxes (seed 5), 12 points in each and 7 quantities per point: 25200 tests, 0 violations, 0 boxes without an enclosure. A test counts as passed if the floating-point value lies in the enclosure widened by 1e-8 for the determinant and by 1e-10 for the other six quantities. The other lines record box sizes and remainders. |
| crosscheck.py | logs/crosscheck.log | First line: largest difference, 2.13e-14, between the floating-point map of fl.py and SciPy DOP853 at 150 random points (seed 11). |
| floatAB.py | logs/floatAB.log | Floating-point search for the smallest margins of the conditions on the edges (A) and on the inner block (B). |
| floatCD.py | logs/floatCD.log | Floating-point search over the periodic orbits in R of period up to 16 at 14 slopes: distance to the boundary of R, largest u(P) over orbit points with abs(r - 0.05) < 0.003 (not exactly at the cut), margin at the entry, largest absolute determinant on W-type orbits. Usage: `python -B floatCD.py NMAX CAP SLOPE ...`, five worker processes. The run took 254 to 349 CPU seconds per slope (mean 301 s). NMAX is the largest period. CAP is the largest number of two-letter cyclic words tried per period; if there are more, a random subset of CAP words is used. The log was made with NMAX = 16 and the slopes 0.0165, 0.0175, 0.0185, 0.0195, 0.0205, 0.0212, 0.0218, 0.022, 0.0222, 0.0226, 0.0232, 0.0245, 0.0262, 0.028. The value of CAP was not recorded. There are at most 4080 words per period up to 16, so any CAP of at least 4080 tries all of them. |

The four logs are unedited and have Chinese labels. soundness.log is encoded in GBK, the other three in UTF-8. In soundness.log the labels of the first line are tests, violations, boxes without an enclosure, mean time. In floatAB.log and floatCD.log the label after the name of a condition means margin, and the numbers are numerical estimates, not bounds. For nonempty samples, floatCD.log reports maxima for u(P) near the cut and for the absolute determinant on W-type orbits. The other margins and distances in the two logs are sample minima. In floatCD.log, -9 for the near-cut maximum and 9 for the entry margin or the minimum excursion outside R indicate that no qualifying sample was found. They were produced with the first version of the library files fl.py, rj.py, maps.py and cellmap.py. The copies here contain the same code; only comments and printed labels were translated. strictE.py has two checks that the first version did not have (the norm must be finite and below 1, the radius finite and nonnegative), and E.txt is from the version here.

To rebuild the C++ check from checks/reimpl_isolation on Windows, run `code\build.cmd` with VS 2022 Build Tools x64, C++17 and /fp:strict, then `code\proof.exe` and `code\proof.exe i` for each integer i from 0 through 7 (about 221 s historically). See [figure instructions](figures/README.md) for numerical illustrations.

## Archived full horseshoe rerun, 2026-12-18

`run.py thm2` was run in full on the supplied horseshoe code with 4 worker processes: link 7 s, sets 498 s, gap 53 s, reverse 13 s. Apart from timings and the order of the lines in v2_sets.jsonl, the results agree with the earlier ones: 24037 and 2927 boxes, none unresolved. The logs in `thm2_horseshoe/logs` are from this run.

`p1_in_L_check` assumes the enclosure (C1) of the periodic point and the uniqueness of the fixed point in L_gamma proved in the paper; it checks only the inclusion.

`historical_logs` holds the sources of some exploratory numbers quoted in the supplementary materials. They are not used in any proof. In its folder contact, `contact_check.txt` is the output of `isolation_long/contact_check.py`, to be run from `isolation_long` (about 45 s, floating point except part A); parts C and D supply items 4 and 5 of Section SC4, part B used superseded models.
