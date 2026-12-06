"""LLM client caching, rubric parsing and the ECGJudge pipeline, offline (a fake client replaces vLLM).
These catch orchestration bugs before any GPU hour is spent."""
from __future__ import annotations

import asyncio
import json

import pytest

from ecgmeta.judges.client import LLMClient, Request, Response, run_collect


class FakeLLM(LLMClient):
    """Answers from a function of the request; counts real calls."""

    def __init__(self, answer):  # noqa: D401  (no network, no openai client)
        self.base_url, self.model, self.concurrency = "fake://", "fake-model", 8
        self.extra_body, self.structured_output = {}, "response_format"
        self.answer, self.calls = answer, 0

    async def _one(self, req: Request, sem: asyncio.Semaphore) -> Response:
        self.calls += 1
        return Response(req.key, self.answer(req), True, None, 10, 5, 0.0, "stop", req.meta)


def test_cache_key_tracks_prompt(tmp_path):
    fake = FakeLLM(lambda r: "ok")
    reqs = [Request(key=f"k{i}", messages=[{"role": "user", "content": f"v1 {i}"}]) for i in range(3)]
    assert len(fake.run(reqs, log_dir=tmp_path)[0]) == 3
    assert fake.run(reqs, log_dir=tmp_path)[0] == []            # all cached
    reqs2 = [Request(key=r.key, messages=[{"role": "user", "content": "v2 " + r.key}]) for r in reqs]
    assert len(fake.run(reqs2, log_dir=tmp_path)[0]) == 3       # changed prompt = new calls
    got = run_collect(fake, reqs, tmp_path, "x")                # v1 rows come back from the log
    assert set(got) == {"k0", "k1", "k2"} and fake.calls == 6


def test_rubric_parse_and_retry(sandbox):
    from ecgmeta.metrics.base import get_metric

    good = json.dumps({"Diagnosis": {"Score": 8, "Explanation": "x"}, "Form": {"Score": 6, "Explanation": "y"},
                       "Rhythm": {"Score": 10, "Explanation": "z"}})  # the original prompt's output format
    answers = iter(['not json', good] * 10)
    fake = FakeLLM(lambda r: good if "valid JSON" in json.dumps(r.messages) else next(answers))
    m = get_metric("report_score", client=fake)
    res = m.score_batch(["Sinus rhythm.", "Atrial fibrillation."], ["Sinus rhythm.", "Sinus rhythm."])
    assert [r.score for r in res] == [pytest.approx(0.8)] * 2  # mean 8/10, as eval_report.compute_score (80/100)
    assert sum(bool(r.raw.get("retried")) for r in res) == 1 and fake.calls == 3  # one bad answer -> one retry
    assert all(r.raw["report_score_0_100"] == pytest.approx(80) for r in res)


def _judge_answer(req: Request) -> str:
    k = req.key.split("|")[1]
    if k == "a1":
        return json.dumps({
            "reference": {"findings": [{"statement": "Sinus rhythm", "code": "SR", "location": None, "certainty": "definite", "negated": False}],
                          "measurements": [{"field": "HR", "raw": "72 bpm"}]},
            "candidate": {"findings": [{"statement": "Atrial fibrillation", "code": "AFIB", "location": None, "certainty": "definite", "negated": False}],
                          "measurements": [{"field": "HR", "raw": "110 bpm"}]}})
    if k == "a2":
        return json.dumps({"errors": [{"type": "rhythm_sub", "code": "SR->AFIB", "reference_statement": "Sinus rhythm",
                                       "candidate_statement": "Atrial fibrillation", "explanation": "rhythm changed"},
                                      {"type": "not_a_type", "code": "X"}]})
    if k == "a3":
        return json.dumps({"reference": {"HR": 72}, "candidate": {"HR": 110}})
    if k == "a6":
        return json.dumps({"contradictions": []})
    return json.dumps({"errors": []})


def test_ecgjudge_pipeline_and_ablation(sandbox):
    from ecgmeta.metrics.base import get_metric

    fake = FakeLLM(_judge_answer)
    j = get_metric("ecgjudge", client=fake)
    (r,) = j.score_batch(["Atrial fibrillation, rate 110."], ["Sinus rhythm at 72 bpm."])
    assert fake.calls == 6                                        # exactly 6 LLM calls per pair
    assert r.score == pytest.approx(1 - 5 / 8)                    # rhythm_sub 3 + HR L2 2
    assert r.raw["ablation"]["minus_a2"] == pytest.approx(1 - 2 / 5)
    assert r.raw["ablation"]["minus_a3"] == pytest.approx(1 - 3 / 6)
    assert r.raw["ablation"]["minus_a4"] == pytest.approx(r.score)
    assert r.raw["invalid_error_items"] == 1 and r.raw["failed_agents"] == []
    assert r.meta["calls"] == 6


def test_single_judge_baselines(sandbox):
    from ecgmeta.metrics.base import get_metric

    def ans(req):
        txt = json.dumps(req.messages)
        if "Step 1 of 2" in txt:
            return json.dumps({"reference": {"HR": 72}, "candidate": {"HR": 110}})
        return json.dumps({"errors": [{"type": "rhythm_sub", "code": "SR->AFIB", "explanation": "x"}]})

    for name, calls in (("single_same_info", 1), ("single_with_tool", 2), ("single_same_budget", 6)):
        fake = FakeLLM(ans)
        (r,) = get_metric(name, client=fake).score_batch(["Atrial fibrillation."], ["Sinus rhythm."])
        assert fake.calls == calls, name
        assert r.score is not None and r.score < 1.0, name
