# Contributing to Noether Twin

Start with `python3 scripts/compare_grids.py`. The first row should contain 9 fallbacks in 16 noisy cases. If it looks different, include the command, revision and output in a [reproduction report](https://github.com/noetherlabs/noether-twin/issues/new/choose).

## A small first change

Choose a [task](README.md#contribute) and fork the repository. For example, add a median column next to each mean in the comparison script. Compute it from the paired differences, keep all 16 noisy realizations in each group and leave the three expected-mean cases out. Check a group with fallbacks and show how the output changes.

```bash
uv sync --locked --python 3.11.15 --extra jax --extra dev
uv run --no-sync pytest -q tests/test_compare_grids.py
```

For optics changes, use the [CPU test settings](.github/workflows/registration.yml) and run the two suites separately.

```bash
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=true OMP_NUM_THREADS=1
uv run --no-sync pytest -q tests --ignore=tests/test_registration_launcher.py
uv run --no-sync pytest -q tests/test_registration_launcher.py
```

## Preserve the study

The [source map](docs/source-provenance.md) records the release files. For an edit to an existing release file, run a command like `python3 scripts/update_source_map.py scripts/compare_grids.py --reason "Add paired medians"` and review the diff. For a new source file, ask a maintainer to register it in the map. Do not change acquisition hashes, replace the historical results or tune on held-out cases. Propose changes to the original model as a separate experiment.

Include the comparison, units, tests and any regressions in the pull request. A table or plotting change needs no new acquisition. Use synthetic examples and [report security concerns privately](SECURITY.md).
