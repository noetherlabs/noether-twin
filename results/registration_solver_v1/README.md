# Mirror registration with eight calibration images

**Noether Twin · Solver study · 29 December 2026**

The original solver fell back to zero on 17 of 32 shifted simulations with fresh photon noise. The revised solver resolved all 32 and reduced prediction loss in all 17 recovered cases. Across 48 noisy trials and three deterministic checks it used 1,301 objective-and-gradient calls, down from 1,547. Both methods used the same eight images per trial and the same agreement threshold.

| Mirror shift | Original fallbacks | Revised fallbacks | Revised 128 vs. nominal 128 | Revised 128 vs. nominal 256 |
|---|---:|---:|---:|---:|
| −0.10 | 8/16 | 0/16 | −3.578 | −0.853 |
| Aligned | 1/16 | 0/16 | +0.012 | +2.605 |
| +0.10 | 9/16 | 0/16 | −3.499 | −0.999 |

Each difference is the mean paired change in Poisson loss per incident scoring photon × 100,000. Negative favours revised 128. Nominal means the alignment was left unchanged. The calibrated 256 grid still gave lower loss in all 48 noisy trials. The revised solver missed the strict aligned-state criterion. A second experiment retained nominal alignment under weak evidence and missed 28 of 32 small shifts. Neither experiment establishes hardware performance.

The [original study](../registration_development_v1/) used different noise draws. Its results, acquisition files and solver are unchanged.

## Read the evidence

- [Full report](REPORT.md) and [Hugging Face dataset](https://huggingface.co/datasets/n01labs/twin-registration-solver-v1) with two separate sets of per-trial records.
- [Solver comparison](solver-trials.csv) · [prospective protocol](solver-PROTOCOL.md) · [tests and intervals](solver-primary.json)
- [Separate decision test](decision-trials.csv) · [prospective protocol](decision-PROTOCOL.md) · [results](decision-primary.json)
- [Revised solver and tests](Registration-solver.zip) · [Full archive with code, arrays, fit traces and verification scripts](https://huggingface.co/datasets/n01labs/twin-registration-solver-v1/resolve/main/Registration-evidence.zip) · [Directory checksums](SHA256SUMS)

The two trial tables contain the 48 and 80 noisy cases. In the complete fit and contrast files, trial −1 denotes a separate deterministic check. The solver fit file also includes the original calibration replay under `historical`. The `joint` method changes both the stopping criterion and the first step. The `guard` method adds the optional decision to withhold a shift. Each contrast subtracts the comparator from the first method. The CSV files here use LF line endings. Frozen digests refer to files inside the evidence archive.

## Verify the archive

Download the full archive separately. Check its SHA-256 before extracting, then use Python 3.11 and NumPy 2.4.6. The checks read retained data without running new optical simulations.

```sh
echo "181825e112abd8a955fae6ef8f414a41149b92eca5787b49542ed50dab74fe81  Registration-evidence.zip" | shasum -a 256 -c -
unzip -q Registration-evidence.zip
cd Registration-evidence
python -B check_files.py
(cd followup && python -B verify.py)
(cd guard && python -B verify.py)
```

Data and report © Noether Labs, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Code is under [Apache-2.0](../../LICENSE). See the [source dataset](https://huggingface.co/datasets/n01labs/twin-registration-development-v1/tree/57f9c9e6bdbe794d199de4de21692c10d27fcfe3) for the original acquisition.
