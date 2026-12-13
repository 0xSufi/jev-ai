"""The usage estimate against usage numbers recorded with real Jev requests."""
import json

import pytest

from jev import usage


def rows(path):
    return [r for r in map(json.loads, open(path, encoding="utf-8")) if r["response"].get("usage")]


@pytest.mark.parametrize("path,in_pct,out_tokens", [
    ("data/golden/playground_pairs.jsonl", 5.0, 3.0),     # jev-1.14.0, docs examples
    ("data/golden/archive_usage.jsonl", 2.0, 5.0),        # jev-1.13.0, archived requests
])
def test_estimate_tracks_recorded_usage(path, in_pct, out_tokens):
    if usage.cl100k() is None:
        pytest.skip("cl100k table not cached")
    in_err, out_err = [], []
    for r in rows(path):
        req, resp = r["request"], r["response"]
        est = usage.estimate(resp["model"], req["state"], req["questions"], resp["answers"], fallback=len)
        in_err.append(abs(est["input_tokens"] - resp["usage"]["input_tokens"]) / resp["usage"]["input_tokens"])
        out_err.append(abs(est["output_tokens"] - resp["usage"]["output_tokens"]))
    assert 100 * sum(in_err) / len(in_err) < in_pct
    assert sum(out_err) / len(out_err) < out_tokens
