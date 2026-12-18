# Stable gaits of every period 2^j in the simplest passive walker

Programs, stored certificates and logs for the computer-assisted parts of the manuscript

> Yuteng Yi, *Stable gaits of every period 2^j in the simplest passive walker: a verifiable criterion and a computer-assisted proof*, 2026.

## Contents

- `code/` is the archive that accompanies the manuscript. `code/CONTENTS.txt` describes the folders, and `code/README_en.md` lists, for every computer-assisted statement, the command, the running time, and what is recomputed or read from storage.

## Quick start

Tested with Python 3.13.5, NumPy 2.1.3, Numba 0.61.0, SciPy 1.15.3, python-flint 0.9.0 and mpmath 1.3.0 on Windows 11. Run from `code/`:

```text
python -B verify_manifest.py
python -B run.py thm1
python -B run.py link
python -B run.py isolation
python -B run.py join
python -B run.py sets
python -B run.py fresh
```

The first command checks the SHA-256 hash of every file. The next four take about two minutes in total, and `sets` takes about ten minutes with four worker processes. `link` reads stored models; `fresh` (about half a minute) rebuilds them in a temporary folder and runs `link` on the rebuilt ones. New runs rewrite the logs, including their timings, so the hash check fails afterwards: work in a copy.

Do not use `python -O`, which disables assertions that the verification relies on.

## Use of AI

AI systems wrote the programs. The manuscript contains a full disclosure.

## License

MIT, see `LICENSE`.
