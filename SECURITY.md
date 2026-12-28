# Reporting a security issue

Email [founders@noether.one](mailto:founders@noether.one) with the repository, revision, affected component and a short description of the impact. Include a minimal synthetic example if one is available. Keep sensitive details out of public issues and pull requests.

Remove access tokens, personal paths, station identifiers and third-party telemetry. If you need to share a private recording, contact us first to arrange an appropriate channel.

## Running the study

Use the maintained `uv.lock` and a fresh virtual environment. The current lock uses filelock 4.7.0. [Source provenance](docs/source-provenance.md) explains the difference from the historical lock.

HCIPy and Matplotlib both require Pillow. The maintained environment builds [Pillow’s upstream fix](https://github.com/python-pillow/Pillow/pull/10641) for [GHSA-rr9w-vmjp-9cg9](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9) from source. The manifest and lock pin the commit and archive checksum. The launcher checks the installation source because multiple builds can share the same development version.

When a fixed wheel is available, update both environment files and the launcher together. Until then, use `uv sync --locked` and avoid evaluating untrusted image expressions.

Only run reviewed code. The launcher checks source hashes and resource limits. It cannot isolate arbitrary Python code. Keep private recordings outside the checkout and load numerical archives with object deserialization disabled.
