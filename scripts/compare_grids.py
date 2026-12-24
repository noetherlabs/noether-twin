"""Recompute the paired loss table from the development units, including fallbacks."""

import json
from pathlib import Path
from statistics import mean

SUMMARY = Path(__file__).resolve().parents[1] / "results/registration_development_v1/summary.json"


def compare(units):
    if len(units) != 51 or len({unit["id"] for unit in units}) != 51:
        raise ValueError("Expected 51 distinct development units")
    for shift in (-0.1, 0.0, 0.1):
        group = [u for u in units if u["true_registration_pitch"] == shift]
        noisy = [u for u in group if u["kind"] == "poisson"]
        if len(noisy) != 16 or sum(u["kind"] == "expected_mean" for u in group) != 1:
            raise ValueError("Expected 16 noisy observations and one mean diagnostic per offset")
        fallbacks = sum(u["fits"]["128"]["status"] != "locally_resolved" for u in noisy)
        deltas = []
        for reference in ("nominal128", "nominal256"):
            key = f"estimated128_minus_{reference}"
            deltas.append(mean(u["scores"]["contrasts"][key]["observed_difference"] for u in noisy))
        yield shift, *deltas, fallbacks


if __name__ == "__main__":
    print("Offset    vs 128    vs 256   Fallbacks")
    for offset, same, finer, count in compare(json.loads(SUMMARY.read_text())["units"]):
        print(f"{offset:+.2f}   {same * 1e5:+.5f}  {finer * 1e5:+.5f}   {count}/16")
