# Stable branches of every period greater than three in the simplest passive walker

Programs, stored certificates and logs for the computer-assisted parts of the manuscript

> Yuteng Yi, *Stable branches of every period greater than three in the simplest passive walker: existence and exponential growth*, 2026.

The simplest passive walker is a two-link mechanical system that walks down a slope; the slope angle is its only parameter. The manuscript proves, with computer assistance and for one of two heel-strike rules, that at slopes in [0.0165, 0.028] the walker has stable branches of period two and of every period q >= 4, and it gives a lower bound for their number. Period three is left open. The inequalities behind the proofs are checked by the programs in this repository; the arguments that connect them to the theorems are in the manuscript.

## Contents

Everything is in `code/`. Start with `code/README_en.md`: it lists, for the computer-assisted statements, the commands, the running times, and what is recomputed or read from storage.

| Folder in `code/` | Content |
|---|---|
| `thm1_stable_gaits` | enclosure of the step map, conditions on the strip, contraction bound, left end (Section 4) |
| `isolation_long` | events of a step and the strike angle (Lemma 2.2); two archived computations at other slopes that the manuscript does not cite |
| `thm2_horseshoe` | horseshoe at slope 0.028 (Section 5) |
| `strata`, `arcs_prefix` | the additional lemmas for the stable branches (Lemmas 6.20, 6.23 and 6.26) |
| `checks` | separately written programs that verify part of the inequalities again, and the counts in Table 3 |
| `figures` | scripts and data for the figures |
| `exploration`, `historical_logs`, `thm1_join` | floating-point explorations, old logs and archived checks; no proof in the manuscript uses them |

The folder names are older than the numbering of the manuscript.

## Quick start

Tested with Python 3.13.5, NumPy 2.1.3, Numba 0.61.0, SciPy 1.15.3, python-flint 0.9.0 and mpmath 1.3.0 on Windows 11 (x64). Work in a copy, because new runs overwrite stored logs and the hash check then fails. Run from `code/`, in this order:

```text
python -B verify_manifest.py
python -B run.py prefix
python -B run.py strata
python -B run.py thm1
python -B run.py isolation
python -B run.py link
python -B run.py sets
python -B run.py reverse
```

The first command checks the SHA-256 hash of every file. The other seven are the computations that the first theorem of the introduction needs. They take about eleven minutes in total, of which `sets` takes about eight with four worker processes. The second theorem needs only `thm1`, `isolation`, `link` and `sets`. `python -B run.py counts` recomputes the numbers of Table 3 in a few seconds.

Do not use `python -O`, which disables assertions that the verification relies on.

## Use of AI

Generative AI systems wrote the programs. The manuscript describes this use and the checks that were made.

## License

MIT, see `LICENSE`.
