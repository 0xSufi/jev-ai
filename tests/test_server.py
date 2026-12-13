"""The HTTP layer against the contract: shapes from TypeSafe's OpenAPI document and docs,
and error bodies recorded from the live API.  A fake engine stands in for the model."""
import gzip
import json
import re

import pytest
import zstandard
from fastapi.testclient import TestClient

from jev.server import create_app


class FakeEngine:
    def count(self, text):
        return len(text.split())

    def answer(self, state, questions):
        out = {}
        for qid, q in questions.items():
            if q["type"] == "noul":
                out[qid] = {"p_yes": 0.98}
            else:
                n = len(q["criteria"])
                out[qid] = {"probs": [0.8] + [0.2 / (n - 1)] * (n - 1) if n > 1 else [1.0]}
        return out


AUTH = {"Authorization": "Bearer sk-test"}
REQ = {"model": "jev-latest", "state": "I was charged twice. Get me a human.",
       "questions": {"is_human_escalation": {"type": "noul", "instructions": "Is the customer asking for a human?"},
                     "tone": {"type": "choice", "instructions": "What is the tone?",
                              "criteria": {"angry": "upset", "calm": None, "excited": "eager"}},
                     "severity": {"type": "score", "instructions": "How severe?", "criteria": ["none", "minor", "major"]}}}


@pytest.fixture
def client():
    return TestClient(create_app(FakeEngine(), {"sk-test"}))


def test_answers_follow_the_openapi_shapes(client):
    r = client.post("/v1/systemone", json=REQ, headers=AUTH)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"model", "answers", "usage"}
    assert body["model"] == "jev-1.14.0"                       # the versioned ID, not the alias
    assert list(body["answers"]) == list(REQ["questions"])     # caller's ids, caller's order
    assert body["answers"]["is_human_escalation"] == {"type": "noul", "noul": 0.98}
    tone = body["answers"]["tone"]
    assert set(tone) == {"type", "choice", "confidence", "probabilities"}
    assert tone["choice"] == "angry" and tone["probabilities"] == {"angry": 0.8, "calm": 0.1, "excited": 0.1}
    assert tone["confidence"] == pytest.approx(0.7)            # (0.8 - 1/3) / (1 - 1/3)
    sev = body["answers"]["severity"]
    assert set(sev) == {"type", "score", "confidence", "legend", "probabilities"}
    assert sev["legend"] == {"0": "none", "1": "minor", "2": "major"} and sev["score"] == pytest.approx(0.3)
    assert set(body["usage"]) == {"input_tokens", "output_tokens"}
    assert all(isinstance(v, int) and v > 0 for v in body["usage"].values())
    assert re.fullmatch(r"req_[0-9a-f]{32}", r.headers["x-typesafe-request-id"])


def test_versioned_ids_and_aliases(client):
    for name, answered in [("jev-latest", "jev-1.14.0"), ("jev-preview", "jev-1.14.0"), ("jev-1.14.0", "jev-1.14.0"), ("jev-1.13.0", "jev-1.13.0")]:
        assert client.post("/v1/systemone", json={**REQ, "model": name}, headers=AUTH).json()["model"] == answered
    r = client.post("/v1/systemone", json={**REQ, "model": "gpt-9"}, headers=AUTH)
    assert r.status_code == 400 and r.json() == {"detail": {"error_type": "api_usage_error", "message": "Unknown model: gpt-9"}}


def test_models_endpoint(client):
    r = client.get("/v1/models", headers=AUTH)
    assert r.status_code == 200
    names = [m["name"] for m in r.json()["models"]]
    assert names == ["jev-latest", "jev-preview"]
    assert all(set(m) == {"name", "description", "release_date"} for m in r.json()["models"])


# ---- bodies recorded from the live API
def test_no_key_is_403(client):
    for r in (client.post("/v1/systemone", json=REQ), client.get("/v1/models"), client.post("/v1/systemone", json={"model": "jev-latest"})):
        assert r.status_code == 403
        assert r.json() == {"detail": {"error_type": "authentication_error", "message": "Must supply an API key! Check your request and try again."}}
        assert r.headers["x-typesafe-request-id"].startswith("req_")


def test_wrong_key_is_401(client):
    r = client.post("/v1/systemone", json=REQ, headers={"Authorization": "Bearer nope"})
    assert r.status_code == 401
    assert r.json() == {"detail": {"error_type": "authentication_error",
                                   "message": "Cannot authenticate with the server. Please check your API key and try again."}}


def test_malformed_json_is_422_even_without_a_key(client):
    r = client.post("/v1/systemone", content=b'{"model":', headers={"Content-Type": "application/json"})
    assert r.status_code == 422
    assert r.json() == {"detail": [{"type": "json_invalid", "loc": ["body", 9], "msg": "JSON decode error", "input": "{}",
                                    "ctx": {"error": "Expecting value"}}]}


def test_unknown_path_is_404(client):
    r = client.get("/nope")
    assert r.status_code == 404 and r.json() == {"detail": "Not Found"}


# ---- validation (422, FastAPI's shape with a text preview of the input)
def test_missing_field(client):
    r = client.post("/v1/systemone", json={"model": "jev-latest", "questions": REQ["questions"]}, headers=AUTH)
    assert r.status_code == 422
    (err,) = r.json()["detail"]
    assert err["type"] == "missing" and err["loc"] == ["body", "state"] and err["msg"] == "Field required"
    assert isinstance(err["input"], str)


def test_malformed_question(client):
    bad = {**REQ, "questions": {"q": {"type": "score"}}}
    r = client.post("/v1/systemone", json=bad, headers=AUTH)
    assert r.status_code == 422
    (err,) = r.json()["detail"]
    assert err["loc"] == ["body", "questions", "q", "score", "criteria"] and err["input"] == '{"type":"score"}'


@pytest.mark.parametrize("question", [
    {"type": "choice", "criteria": {}},
    {"type": "choice", "criteria": {str(i): None for i in range(256)}},
    {"type": "score", "criteria": []},
    {"type": "score", "criteria": [str(i) for i in range(11)]},
])
def test_criteria_bounds(client, question):
    assert client.post("/v1/systemone", json={**REQ, "questions": {"q": question}}, headers=AUTH).status_code == 422


def test_bounds_accepted(client):
    ok = {"a": {"type": "choice", "criteria": {str(i): None for i in range(255)}},
          "b": {"type": "score", "criteria": [str(i) for i in range(10)]}, "c": {"type": "noul"}}
    r = client.post("/v1/systemone", json={**REQ, "questions": ok}, headers=AUTH)
    assert r.status_code == 200 and len(r.json()["answers"]["a"]["probabilities"]) == 255


def test_no_questions(client):
    assert client.post("/v1/systemone", json={**REQ, "questions": {}}, headers=AUTH).status_code == 422


def test_unknown_question_type(client):
    r = client.post("/v1/systemone", json={**REQ, "questions": {"q": {"type": "essay"}}}, headers=AUTH)
    assert r.status_code == 400 and r.json() == {"detail": {"error_type": "api_usage_error", "message": "Invalid request."}}


def test_state_may_be_string_object_or_array(client):
    for state in ("text", {"a": {"b": [1, 2]}}, ["x", {"y": 1}]):
        assert client.post("/v1/systemone", json={**REQ, "state": state}, headers=AUTH).status_code == 200
    assert client.post("/v1/systemone", json={**REQ, "state": 5}, headers=AUTH).status_code == 422


# ---- request rules
def _post(client, data, **headers):
    return client.post("/v1/systemone", content=data, headers={**AUTH, "Content-Type": "application/json", **headers})


def test_compression(client):
    raw = json.dumps(REQ).encode()
    assert _post(client, gzip.compress(raw), **{"Content-Encoding": "gzip"}).status_code == 200
    assert _post(client, gzip.compress(raw), **{"Content-Encoding": "x-gzip"}).status_code == 200
    assert _post(client, zstandard.ZstdCompressor().compress(raw), **{"Content-Encoding": "zstd"}).status_code == 200
    assert _post(client, raw, **{"Content-Encoding": "br"}).status_code == 415
    assert _post(client, gzip.compress(gzip.compress(raw)), **{"Content-Encoding": "gzip, gzip"}).status_code == 415
    assert _post(client, b"not gzip at all", **{"Content-Encoding": "gzip"}).status_code == 400


def test_nesting_limit(client):
    def nested(n):
        v = "x"
        for _ in range(n):
            v = [v]
        return v
    assert client.post("/v1/systemone", json={**REQ, "state": nested(64)}, headers=AUTH).status_code == 200
    assert client.post("/v1/systemone", json={**REQ, "state": nested(65)}, headers=AUTH).status_code == 400


def test_numbers_must_be_finite(client):
    for bad in ("NaN", "Infinity", "-Infinity", "1e400"):
        data = json.dumps({**REQ, "state": {"n": 0}}).replace('"n": 0', f'"n": {bad}').encode()
        assert _post(client, data).status_code == 400, bad


def test_bom_and_invalid_utf8(client):
    assert _post(client, b"\xef\xbb\xbf" + json.dumps(REQ).encode()).status_code == 400
    assert _post(client, b'{"model": "\xff"}').status_code == 400


def test_body_over_32_mib(client):
    r = _post(client, b'{"state": "' + b"a" * (32 * 1024 * 1024) + b'"}')
    assert r.status_code == 413


def test_context_limits(client):
    words = lambda n: " ".join(["w"] * n)
    assert client.post("/v1/systemone", json={**REQ, "state": words(31_000)}, headers=AUTH).status_code == 200
    r = client.post("/v1/systemone", json={**REQ, "state": words(33_000)}, headers=AUTH)        # state + one question > 32k
    assert r.status_code == 400 and r.json()["detail"]["error_type"] == "max_tokens_exceeded"
    many = {f"q{i}": {"type": "noul", "instructions": words(1_000)} for i in range(40)}        # 30k + 40k > 64k per request
    assert client.post("/v1/systemone", json={**REQ, "state": words(30_000), "questions": many}, headers=AUTH).status_code == 400
    long = {**AUTH, "TypeSafe-Danger-Zone-Long-Context": "true"}
    assert client.post("/v1/systemone", json={**REQ, "state": words(33_000)}, headers=long).status_code == 200


def test_images_are_refused_not_guessed(client):
    box = {**REQ, "questions": {"where": {"type": "box", "instructions": "the logo"}}}
    r = client.post("/v1/systemone", json=box, headers={**AUTH, "TypeSafe-Danger-Zone-Images": "true"})
    assert r.status_code == 400 and r.json()["detail"]["error_type"] == "api_usage_error"


def test_docs_examples_round_trip(client):
    """Every example request in TypeSafe's docs is accepted and answered in the recorded answer's shape."""
    n = 0
    for line in open("data/golden/playground_pairs.jsonl", encoding="utf-8"):
        rec = json.loads(line)
        r = client.post("/v1/systemone", json=rec["request"], headers=AUTH)
        assert r.status_code == 200, r.text
        ours, theirs = r.json()["answers"], rec["response"]["answers"]
        assert list(ours) == list(theirs)
        for k in theirs:
            assert set(ours[k]) == set(theirs[k]), k
            for field in ("probabilities", "legend"):
                if field in theirs[k]:
                    assert set(ours[k][field]) == set(theirs[k][field])
        n += 1
    assert n >= 10
