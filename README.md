<p align="center">
  <a href="https://github.com/noetherlabs/noether-twin/blob/main/results/registration_development_v1/README.md">
    <img src="https://raw.githubusercontent.com/noetherlabs/.github/4808528fb982fb54c6d24ea83d836aeebc90ae23/assets/noether-twin.png" alt="Noether Twin" width="100%">
  </a>
</p>

<p align="center"><strong>Can eight calibration images replace a finer optical model?</strong></p>

<p align="center">
  <a href="results/registration_development_v1/README.md">Study</a> &nbsp;·&nbsp;
  <a href="docs/twin-registration.md">Protocol</a> &nbsp;·&nbsp;
  <a href="#install-and-check">Reproduce</a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/datasets/n01labs/twin-registration-development-v1">Dataset</a> &nbsp;·&nbsp;
  <a href="results/registration_development_v1/summary.json">Results&nbsp;JSON</a>
</p>

<p align="center">
  <a href="https://github.com/noetherlabs/noether-twin/actions/workflows/registration.yml"><img src="https://img.shields.io/github/actions/workflow/status/noetherlabs/noether-twin/registration.yml?branch=main&amp;label=tests" alt="Noether Twin test status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/code-Apache--2.0-555b86" alt="Code license, Apache 2.0"></a>
</p>

**Noether Twin** tests how accurately an optical model predicts what a telescope will see. We shifted a simulated mirror relative to the telescope pupil, then used eight calibration images to estimate the shift. We scored the model on new images.

One model estimates the shift on a 128-sample pupil grid. The other keeps the nominal alignment and doubles the resolution to 256 samples.

## Registration or resolution?

**The finer grid gave lower mean predictive loss in all three alignment states.** Estimating the shift helped on the 128-sample grid in both shifted states.

![Predictive loss for each mirror offset, with nominal fallbacks marked separately](results/registration_development_v1/predictive-loss.png)

[Read the paired results](results/registration_development_v1/README.md#predictive-loss) · [Inspect the fit diagnostics](results/registration_development_v1/README.md#coverage-and-numerical-diagnosis)

The estimator uses five starting points. If the fits fail its acceptance checks, it keeps the nominal alignment. At 128 samples, **18 of 32** noisy shifted cases fell back to the nominal model, nine in each direction. All 18 count in the averages.

## Included

- An independent HCIPy simulation and differentiable dLux models at 64, 128 and 256 pupil samples.
- A fit for one lateral mirror shift using labelled phase-diversity images, with a fixed budget for proposals and confirmations.
- Optical reference calculations, finite-difference checks and tests with injected data.
- All 51 development cases, 153 fits and 1,377 losses, with code to regenerate three figures.

Across all grids, the 63 unresolved fits met the stationarity criterion. Their endpoints disagreed beyond the allowed tolerance. This numerical disagreement leaves open whether the physical shift is identifiable.

## Install and check

Use [uv](https://docs.astral.sh/uv/) and a fresh environment. The distribution and import names remain `noether-optics` and `noether_optics` to preserve the acquisition source. Keep this environment separate from other Noether repositories using those names.

```bash
git clone https://github.com/noetherlabs/noether-twin.git
cd noether-twin
uv sync --locked --python 3.11.15 --extra jax --extra dev
JAX_PLATFORMS=cpu JAX_ENABLE_X64=true OMP_NUM_THREADS=1 \
  uv run --no-sync pytest tests/bench/test_twin_registration.py tests/twin/test_static_mirror.py -q
uv run --no-sync python scripts/plot_registration_development.py --output figures
```

The plotting command rebuilds the figures from [the saved summary](results/registration_development_v1/summary.json) without running any new fits.

<details>
<summary>How the correctness checks run</summary>

The [correctness workflow](.github/workflows/registration.yml) pins Python 3.11.15 and the committed dependency lock. Linux includes memory inherited before `exec` in a child’s lifetime peak. Running the scientific tests and launcher tests in separate interpreters keeps the optical model out of the resource-limit fixtures. Each suite produces its own JUnit report.

</details>

## Reproduce the study

The [protocol](docs/twin-registration.md) specifies the optics, observation seeds, call budgets and resource limits. The launcher checks the source and pinned runtime, then runs the frozen study with one CPU worker and JAX float64.

```bash
uv run --no-sync python scripts/run_registration.py NEW_OUTPUT_ROOT --min-free-gib 4
```

Choose a fresh output root. The launcher writes the study to `packet/`, logs and caches to `runtime/` and the completion status or stopping reason to `receipt.json`. Failed runs keep their partial output. Retry in a new root.

<details>
<summary>Resource limits and storage checks</summary>

The launcher samples wall time (30 minutes), process-group memory (4 GiB), packet size (512 MiB logical / 1 GiB allocated), runtime output (256 MiB) and the requested free-space reserve. At exit it checks the owned child’s kernel-reported peak memory, including pre-`exec` memory, against the same 4 GiB limit. Earlier unrelated children do not contribute.

Add `--reserve-path PATH` for each additional backing filesystem, including a disk-image backing directory. Free space on a virtual volume alone may overstate available space on its backing store.

The checkout lock coordinates this launcher only. The sampled controls support reproduction of reviewed code. They provide no sandbox, real-time guarantee or scientific qualification. Source archives run without discovering a parent Git repository. Each execution records its own timings and artifact identities.

</details>

## Scope

The experiment assumes a known flat incoming wavefront, fixed flux, gain and diversity, and three mirror–pupil offsets. Each state has 16 noisy realizations and a separate mean-image diagnostic. These simulations measure image prediction. Hardware performance, calibration drift and closed-loop control require separate tests. Component timings include evidence I/O.

The [raw dataset](https://huggingface.co/datasets/n01labs/twin-registration-development-v1) includes the unchanged 790-file acquisition, a 51-row index and scientific provenance under CC BY 4.0. See the [pinned loading example](docs/twin-registration.md#load-the-retained-data). These are development results. Held-out performance remains untested.

[Noether Labs](https://github.com/noetherlabs) · [Source provenance](docs/source-provenance.md) · [Apache-2.0 for code, documentation and derived artifacts](LICENSE)
