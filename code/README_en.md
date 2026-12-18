# Passive walker computational certificates

Run from this directory in a disposable copy. Verify the untouched distribution first with `python -B verify_manifest.py`. Each short name X below means `python -B run.py X`. Stop on any nonzero exit. Proofs in the paper supply the analytical implications. Times are approximate wall seconds on the replay machine unless marked historical or CPU. They were not all measured in one run: the entries marked historical come from earlier runs, and the last section gives the later full rerun of thm2.

| Conclusion | Required computations | Seconds | What is computed |
|---|---|---:|---|
| Theorem 1.1, attracting gaits on [0.0165,0.028] | **thm1, link, sets** in that order | 35.10 + 6.95 + 224 historical | Build the map and check strip, cyclic cells, derivative bound and left cycle. Recompute the right interface from the stored extended map. Rebuild the h-set certificates (sets stage of thm2). |
| Connected-set corollary from 0.004 | **thm1, link, sets**, then **isolation, join** | add 53.00 + 22.52 | Rebuild both isolation covers, fixed-point continuation and both endpoint graphs. |
| Horseshoe and both inclusions | **thm2** | link 6.95, sets 224 and gap 24 historical, reverse 13.88 | Runs link, sets, gap and reverse. Reuses the extended map and h-set coordinates. Both summaries must report ALL_VERIFIED with zero unresolved boxes. |
| First four period doublings | First- and second-paper checks below, then **thm3** | minutes for archived intervals, 20.73 for thm3 | Check the archived eight-cycle birth and regular covers and their join. Recompute the crossing direction and first bracket. |
| Fresh eight-cycle cover | **rebuild8** in place of thm3 | about 1.1 CPU hours | Rebuild the birth and regular covers from supplied critical data, then run the checks. Start with empty logs in the two cover directories under thm3_branches. Keep snapshots. |
| Two quadratic tangencies | **thm4** or **audit** | 141 historical or 13.65 | thm4 regenerates jets. audit uses stored jets. Both check sections 38 and 70, events, nontriviality, and the inclusion of the period-one saddle in L_gamma (p1_in_L_check, Lemma SM3.2). |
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
* `isolation_long/replay/logs/ext_c2.npz` can replace the supplied copy in `thm2_horseshoe/logs` to rebuild the input of link. The standalone `reverse` uses the matching v2_sets.jsonl and v2_sets_summary.json. It checks 24037 boxes, 13134 with successors and 7174 relevant parts, none outside the interior. Keep the summary with its data.
* The branch checker compares three kernel files byte for byte by SHA-256 against the birth snapshot and checks the common regular box, critical slopes and radii. It is independent of file dates. The replay checks 650 birth boxes and 891 regular boxes plus the terminal certificate. Keep the two jets in thm4_tangencies/replay/logs for audit. See its audit.txt for the two corrected sections and final PASS.

## Earlier branch certificates

Run each block from the indicated directory, extracting into empty subdirectories. Require a successful radius, the critical slope and normal form output, PART 1/2/3 VERIFIED for each assembled curve and zero failures in all strike tests.

From `thm3_branches/paper1` for the first two flips and the period-two curve (used only in Theorem 7.1), run

```text
python -B crit.py
python -B pdrun3.py
python -B crit_n.py p2_crit.npy 0.017669374862463
python -B -m zipfile -e runs5/p2_branch_intervals.zip check2
python -B p1final.py 4 1000 check2/result.json check2
python -B assemble.py check2
python -B part3.py check2/c10.jsonl
python -B strike_p1.py
python -B -m zipfile -e runs/stable_runs.zip stable
```

Run `python -B strike_d.py FILE 20` on each check2/c*.jsonl and `python -B strike_a.py FILE 40` on each extracted stable_*.jsonl. To regenerate the period-two sweep, pass each row of jobs5.txt to `python -B branch2.py` with fresh outputs (7331 CPU seconds historically). For stable pieces use `python -B sweep.py LO HI OUTPUT.jsonl stable` with endpoints from the file names.

The unstable parents and short-period checks are included for reference. No theorem of the paper uses them (Remark SM2.12).

On 2026-12-18 the critical gaits at gamma_3 (326 s) and gamma_4 (2857 s) and parts 1 and 3 of the period-four curve (45 s and 452 s) were recomputed. For part 2 only the archived 1958 intervals were checked. In `thm3_branches/logs/recomputed_20261218/`, `run1_20261218.txt` contains command tails only. Its crit_n_hp.py attempt timed out at 900 s (exit 124). Use `crit_n_hp_gamma4.txt` for the successful 2857 s run and `crit_gamma3.txt`, `part1.txt`, `part2_assemble.txt` and `part3.txt` for the other full outputs.

From `thm3_branches/paper2` for the next two flips, the four-cycle, unstable parents and short-period checks, run

```text
python -B crit_n.py p4_crit.npy 0.018160119563569
python -B crit_n_hp.py p8_crit.npy 0.018264811850481626 320 40
python -B strike8.py
python -B -m zipfile -e runs4/p4_branch_intervals.zip check4
python -B p1final_4.py 8 200 check4/result.json check4
python -B assemble4.py check4
python -B part3_4.py check4/c08.jsonl
python -B -m zipfile -e runsU_unstable_intervals.zip checkU
python -B assembleU.py checkU/u1a.jsonl checkU/u1b.jsonl checkU/u1c.jsonl
python -B assembleU.py checkU/u2a.jsonl checkU/u2a2.jsonl checkU/u2b.jsonl checkU/u2b2.jsonl checkU/u2b3.jsonl checkU/u2c.jsonl
python -B assembleE.py runsE2
python -B short_b.py point
```

Check all eight strikes. Run `python -B strike_4.py FILE 20` on each check4/c*.jsonl. Apply strike_a.py with group size 40 to checkU/u1*.jsonl and strike_d.py with 20 to checkU/u2*.jsonl. Check both unstable sweeps, the 6561 short intervals with zero unresolved and the point Krawczyk inclusion. The four-cycle rebuild uses branch4.py and jobs4_actual.txt including the c05 restart and BASES=qr where indicated (10594 CPU seconds historically).

The nine u1_start_* and u2_start_* arrays in jobsU_actual.txt and eight sh_* arrays in jobsE_actual.txt are missing. U and E support assembly from archived intervals only (historical sweeps 9101 and 9763 seconds). The eight e*.jsonl files are already unpacked. The bracket2_check.py input u2_start_0.0176693749.npy is also missing. Its historical output is in runsU/bracket2_check_output.txt.

## Independent checks

| Command | Time | Scope |
|---|---:|---|
| `AB`, `E` | 21.21, 60.28 s | Rebuild adaptive inequalities and the endpoint SCC check. |
| `CD`, `CD0685` | 925, 4524 CPU s historical | Rebuild 33 slabs each with determinant thresholds 1 and 0.685 respectively. Archived strictCD.txt and strictCD_0685.txt both report zero unresolved slabs. Their labels were translated into English. |
| `interface` | 70.65 s | Rebuild 3432 models, graph and covering, dominance and injectivity checks at 0.028 plus or minus 1e-16 only. |
| `archived` | under 1 s | Check both saved slab logs and the independent C++ isolation logs, including all eight positive B margins. |

`checks/reimpl_thm1` also holds four programs that are not part of any proof, with their logs. They are the sources of the sampled and floating-point numbers quoted beside the rigorous margins in Table SM4.2, and of the comparison with a second integrator.

| Program | Log | Content |
|---|---|---|
| t2.py | logs/soundness.log | First line: containment test of the interval map. 300 random parameter boxes (seed 5), 12 points in each and 7 quantities per point: 25200 tests, 0 violations, 0 boxes without an enclosure. A test counts as passed if the floating-point value lies in the enclosure widened by 1e-8 for the determinant and by 1e-10 for the other six quantities. The other lines record box sizes and remainders. |
| crosscheck.py | logs/crosscheck.log | First line: largest difference, 2.13e-14, between the floating-point map of fl.py and SciPy DOP853 at 150 random points (seed 11). |
| floatAB.py | logs/floatAB.log | Floating-point search for the smallest margins of the conditions on the edges (A) and on the inner block (B). |
| floatCD.py | logs/floatCD.log | Floating-point search over the periodic orbits in R of period up to 16 at 14 slopes: distance to the boundary of R, largest u(P) over orbit points with abs(r - 0.05) < 0.003 (not exactly at the cut), margin at the entry, largest absolute determinant on W-type orbits. Usage: `python -B floatCD.py NMAX CAP SLOPE ...`, five worker processes. The run took 254 to 349 CPU seconds per slope (mean 301 s). NMAX is the largest period. CAP is the largest number of two-letter cyclic words tried per period; if there are more, a random subset of CAP words is used. The log was made with NMAX = 16 and the slopes 0.0165, 0.0175, 0.0185, 0.0195, 0.0205, 0.0212, 0.0218, 0.022, 0.0222, 0.0226, 0.0232, 0.0245, 0.0262, 0.028. The value of CAP was not recorded. There are at most 4080 words per period up to 16, so any CAP of at least 4080 tries all of them. |

The four logs are unedited and have Chinese labels. soundness.log is encoded in GBK, the other three in UTF-8. In soundness.log the labels of the first line are tests, violations, boxes without an enclosure, mean time. In floatAB.log and floatCD.log the label after the name of a condition means margin, and the numbers are numerical estimates, not bounds. For nonempty samples, floatCD.log reports maxima for u(P) near the cut and for the absolute determinant on W-type orbits. The other margins and distances in the two logs are sample minima. In floatCD.log, -9 for the near-cut maximum and 9 for the entry margin or the minimum excursion outside R indicate that no qualifying sample was found. They were produced with the first version of the library files fl.py, rj.py, maps.py and cellmap.py. The copies here contain the same code; only comments and printed labels were translated. strictE.py has two checks that the first version did not have (the norm must be finite and below 1, the radius finite and nonnegative), and E.txt is from the version here.

To rebuild the C++ check from checks/reimpl_isolation on Windows, run `code\build.cmd` with VS 2022 Build Tools x64, C++17 and /fp:strict, then `code\proof.exe` and `code\proof.exe i` for each integer i from 0 through 7 (about 221 s historically). See [figure instructions](figures/README.md) for numerical illustrations.

## Full rerun on the final code, 2026-12-18

`run.py thm2` was run in full on this version with 4 worker processes: link 7 s, sets 498 s, gap 53 s, reverse 13 s. Apart from timings and the order of the lines in v2_sets.jsonl, the results agree with the earlier ones: 24037 and 2927 boxes, none unresolved. The logs in `thm2_horseshoe/logs` are from this run.

`p1_in_L_check` assumes the enclosure (C1) of the periodic point and the uniqueness of the fixed point in L_gamma proved in the paper; it checks only the inclusion.

`historical_logs` holds the sources of some exploratory numbers quoted in the supplementary materials. They are not used in any proof. In its folder contact, `contact_check.txt` is the output of `isolation_long/contact_check.py`, to be run from `isolation_long` (about 45 s, floating point except part A); parts A, C and D are quoted, part B used superseded models. `feas.txt` is a record of an exploratory sampling near slope 0.0225; the program that wrote it is not included.
