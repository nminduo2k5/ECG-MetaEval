"""Original rubric prompts and the vendored CRIMSON code are used exactly as published (RULES.md mục 11,
decisions 21-23). Offline: no model, no GPU."""
from __future__ import annotations

import importlib.util
import json
import sys

import pytest

from ecgmeta.config import PATHS, REPO_ROOT, models
from ecgmeta.judges import rubrics as R
from ecgmeta.metrics import transfer as T

C, REF = "Atrial fibrillation. Left axis deviation.", "Sinus rhythm. Left anterior fascicular block."


# ---------------------------------------------------------------- integrity
def test_verbatim_prompts_and_vendored_crimson_are_unchanged():
    assert R.check_originals() == []
    assert T.check_crimson_vendor() == []


def test_integrity_check_detects_a_changed_file(tmp_path, monkeypatch):
    for rel in T.CRIMSON_SHA256:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes((T.CRIMSON_DIR / rel).read_bytes())
    monkeypatch.setattr(T, "CRIMSON_DIR", tmp_path)
    assert T.check_crimson_vendor() == []
    p = tmp_path / "CRIMSON" / "prompt_parts.py"
    p.write_bytes(p.read_bytes() + b"\n")
    assert len(T.check_crimson_vendor()) == 1
    with pytest.raises(RuntimeError, match="modified"):
        T.crimson_class()


# ---------------------------------------------------------------- #9 Report Score (PULSE)
def test_report_score_wrapper_is_eval_report_line_53():
    m = R.ReportScore()
    p = (PATHS.prompts_dir / "rubrics/original/pulse_report_eval_prompt.txt").read_text(encoding="utf-8")
    want = (p + " \n [The Start of Ground Truth Report]\n " + REF + "\n [The End of Ground Truth Report]\n"
            " [The Start of Generated Report]\n " + C + "\n [The End of Generated Report]")
    assert m.messages(C, REF) == [{"role": "user", "content": want}]
    (req,) = m._requests([C], [REF])
    assert req.json_mode and req.json_schema is None  # response_format json_object, as in the original call


def test_report_score_aggregation():
    m = R.ReportScore()
    sc, raw = m.parse_score({"Diagnosis": {"Score": 10, "Explanation": "a"}, "Form": {"score": 5},
                             " Rhythm ": {"SCORE": "0"}})
    assert sc == pytest.approx(0.5) and raw["report_score_0_100"] == pytest.approx(50)
    assert raw["aspects"] == ["diagnosis", "form", "rhythm"]
    for bad in ({"Diagnosis": {"Score": 11}}, {"Diagnosis": {"Score": True}}, {"Diagnosis": 7}, {}, [], None):
        assert m.parse_score(bad)[0] is None


# ---------------------------------------------------------------- #10 GEM / ECG-R1
def test_gem_prompt_is_rendered_like_generate_gpt_eval():
    import jinja2

    t = (PATHS.prompts_dir / "rubrics/original/gem_prompts_evaluation.txt").read_text(encoding="utf-8")
    want = jinja2.Template(t, trim_blocks=True, lstrip_blocks=True).render(generated=C, groundtruth=REF)
    (msg,) = R.GEMGrounded().messages(C, REF)
    assert msg["content"] == want and "{{" not in want
    # candidate in the "Generated" slot, reference in the "Ground Truth" slot
    assert want.index("## Generated ECG Interpretation") < want.index(C) < want.index("## Ground Truth") < want.index(REF)


def test_gem_items_and_notebook_aggregation():
    obj = R.parse_json_or_literal(
        "Here: {'DiagnosisAccuracy': [{'Score': 2, 'Explanation': 'x'}, {'Score': 0}, {'Score': '+1'}, {'Score': -1}],"
        " 'LeadAssessmentCoverage': [{'Score': 8}, {'Score': 7}], 'LeadAssessmentAccuracy': [{'Score': 6}],"
        " 'ECGFeatureGrounding': [{'Score': 80}], 'AnalysisRelevance': [], 'Unknown': [{'Score': 1}]}")
    items = R.gem_items(obj)
    assert items["DiagnosisAccuracy"] == [2, 0, 1, -1] and "Unknown" not in items
    assert items["GroundedECGUnderstanding"] == [80]  # paper name -> repo name
    agg = R.gem_aggregate(items)
    assert agg["DiagnosisAccuracy"] == pytest.approx(50)  # 2 of 4 items > 0
    assert agg["LeadAssessmentCoverage"] == pytest.approx(100)  # min(15, 12) / 12
    assert agg["LeadAssessmentAccuracy"] == pytest.approx(25)  # 6 / 24
    assert agg["GroundedECGUnderstanding"] == 80 and agg["AnalysisRelevance"] == 0
    sc, raw = R.GEMGrounded().parse_score({"parse": "whole", "response": obj})
    assert sc == pytest.approx(0.5) and raw["criteria"]["DiagnosisAccuracy"] == pytest.approx(50)
    assert R.gem_aggregate({"DiagnosisAccuracy": []})["DiagnosisAccuracy"] == 0  # empty list -> 0, as the notebook
    assert R.gem_items({"DiagnosisAccuracy": [{"Score": True}]})["DiagnosisAccuracy"] is None
    assert R.GEMGrounded().parse_score({"parse": "whole", "response": {"AnalysisRelevance": [{"Score": 1}]}})[0] is None


GEM_BASE = '{"DiagnosisAccuracy": [{"Score": 2, "Explanation": "ok"}, {"Score": 0, "Explanation": "missed"}], '


@pytest.mark.parametrize("reply, how", [
    (GEM_BASE + '"AnalysisRelevance": [{"Score": 1}]}', "whole"),
    ("[" + GEM_BASE + '"AnalysisRelevance": [{"Score": 1}]}]', "whole"),               # [ {...} ] wrapper
    ('{"Response": ' + GEM_BASE + '"AnalysisRelevance": [{"Score": 1}]}}', "whole"),  # {"Response": {...}}
    (GEM_BASE + '"LeadAssessmentAccuracy": [{"Score": 1, "Explanation": "the "ST" segment"}]}', "per_key_da"),
    (GEM_BASE + '"AnalysisCompleteness": [{"Score": 1, "Explanation": "a\nb"}]}', "per_key_da"),  # raw newline
    (GEM_BASE + '"AnalysisRelevance": [{"Score": 1}]}\nNote: scores are in {0, 1, 2}', "per_key_da"),
    ('{"DiagnosisAccuracy": [{"Score": +2, "E": null}, {"Score": 0, "E": true}]}', "per_key_da"),
    (GEM_BASE + '"AnalysisRelevance": [{"Score": 1, "Explan', "per_key_da"),            # cut after the DA list
    ('{"DiagnosisAccuracy": [{"Score": 2, "Explanation": "see [V1]"}, {"Score": 0, "Explanation": "x]"}]}}}',
     "per_key_da"),                                                                     # ']' inside a string
])
def test_gem_reads_diagnosis_accuracy_on_its_own_like_the_notebook(reply, how):
    """A defect elsewhere in the reply must not void DiagnosisAccuracy (GEM's notebook reads each criterion
    separately): every reply below scores DA = 1 of 2 items > 0."""
    m = R.GEMGrounded()
    p = m.parse(reply)
    sc, raw = m.parse_score(p)
    assert (p["parse"], sc) == (how, pytest.approx(0.5)) and raw["parse"] == how


def test_gem_without_a_readable_diagnosis_list_is_retried():
    m = R.GEMGrounded()
    assert m.parse("no json at all") is None
    p = m.parse('{"AnalysisRelevance": [{"Score": 1}]}')
    assert m.parse_score(p)[0] is None
    p = m.parse('{"DiagnosisAccuracy": [{"Score": "2/2"}]}')  # GEM's notebook cannot read this item either
    assert p is not None and m.parse_score(p)[0] is None


# ---------------------------------------------------------------- #12 ECG-LLM
def test_ecg_llm_system_drops_only_the_ptbxl_block():
    orig = (PATHS.prompts_dir / "rubrics/original/ecg_llm_system.txt").read_text(encoding="utf-8")
    sys_prompt = R.ecg_llm_system()
    block = ("For PTB-XL ground truth: #Added only for PTB-XL evaluation\n"
             "- Use the Original report as the primary reference.\n"
             "- Use the English report only as a translation aid.\n"
             "- Do not treat the English report as an additional independent list of required findings.\n\n")
    assert block in orig and orig.replace(block, "") == sys_prompt
    assert "PTB-XL" not in sys_prompt and sys_prompt.endswith("\n\nReturn only valid JSON.")


def test_ecg_llm_messages_and_score():
    m = R.ECGLLMRubric()
    system, user = m.messages(C, REF)
    assert system == {"role": "system", "content": R.ecg_llm_system()}
    assert user["content"].startswith(f"GROUND TRUTH:\n{REF}\n\nMODEL ANSWER:\n{C}\n")
    assert '{\n  "correctness": int,' in user["content"] and "{{" not in user["content"]
    assert m.parse_score({"correctness": 2, "completeness": 1, "specificity": 1, "total_score": 9})[0] == pytest.approx(4 / 6)
    assert m.parse_score({"correctness": 3, "completeness": 1, "specificity": 1})[0] is None
    assert m.parse_score({"correctness": 2, "completeness": 1})[0] is None


# ---------------------------------------------------------------- #8 CE-F1 (reconstruction)
def test_ce_groups_match_ecg_chat_table_2():
    from ecgmeta.ecgerr.lexicon import get_lexicon

    groups = [R.ce_group(c) for c in get_lexicon().codes]
    assert (groups.count("disease"), groups.count("form"), groups.count("rhythm")) == (40, 19, 12)
    filled = R.fill("rubrics/ce_f1_labels.txt", REPORT=C, CE_LIST=R.ce_list())
    assert "$" not in filled and "AFIB | rhythm |" in filled and "NDT | form |" in filled


def test_ce_labels_are_regrouped_and_unknown_codes_dropped():
    lab, unknown = R.CEF1.labels_of({"Disease": ["AFIB", "IMI"], "form": [], "rhythm": ["XYZ", "NDT"]})
    assert lab == {"disease": {"IMI"}, "form": {"NDT"}, "rhythm": {"AFIB"}} and unknown == ["XYZ"]
    assert R.CEF1.labels_of({"disease": "IMI"}) is None and R.CEF1.labels_of("x") is None
    # an object with none of the three groups is not a labelling ("no codes" would bias every pair of that text)
    assert R.CEF1.labels_of({}) is None and R.CEF1.labels_of({"codes": ["IMI"]}) is None
    assert R.CEF1.labels_of({"labels": {"disease": ["IMI"]}}) is None


def test_deepecgtok_rejects_non_list_counts():
    m = R.DeepECGTokJudge()
    assert m.parse_score({"identified": ["SR"], "missed": "none", "hallucinated": "None",
                          "reference_values": {}, "candidate_values": {}})[0] is None
    assert m.parse_score(["SR"])[0] is None
    sc, raw = m.parse_score({"identified": ["SR"], "missed": [], "hallucinated": None,
                             "reference_values": {"HR": 70}, "candidate_values": {"HR": 74}})
    assert sc == 1.0 and (raw["I"], raw["M"], raw["H"]) == (2, 0, 0)


def _retry_requests(metric):
    """The '|retry' requests a metric sends after an unreadable answer."""
    if isinstance(metric, R.CEF1):
        return metric._label_requests([C], "|retry", "Return only valid JSON.")
    return metric._requests([C], [REF], suffix="|retry", extra_msg="Return only valid JSON with the requested keys.")


@pytest.mark.parametrize("cls", [R.ReportScore, R.GEMGrounded, R.ECGLLMRubric, R.DeepECGTokJudge, R.CEF1])
def test_retries_never_send_two_turns_of_the_same_role(cls):
    """Gemma 3 chat templates (MedGemma, an E5 backbone) reject two user turns in a row: the reminder is appended
    to the last user turn, and the first-attempt request is unchanged."""
    m = cls()
    (rq,) = _retry_requests(m)
    roles = [x["role"] for x in rq.messages]
    assert all(a != b for a, b in zip(roles, roles[1:])) and roles[-1] == "user"
    first = (m._label_requests([C]) if isinstance(m, R.CEF1) else m._requests([C], [REF]))[0]
    assert [x["role"] for x in first.messages] == roles
    assert rq.messages[-1]["content"].startswith(first.messages[-1]["content"] + "\n\n")
    assert rq.messages[:-1] == first.messages[:-1]


def test_ecgjudge_retry_keeps_one_user_turn():
    from ecgmeta.judges.ecgjudge import ECGJudge

    j = ECGJudge.__new__(ECGJudge)
    j.temperature, j.max_tokens, j.seed = 0.0, 512, 0
    rq = j._req("k", "prompt", None, retry=True)
    assert [x["role"] for x in rq.messages] == ["user"] and rq.messages[0]["content"].startswith("prompt\n\n")


def test_structured_output_none_refuses_json_mode():
    """'none' would silently drop Report Score's original JSON mode while the cache key and log still say it was
    sent."""
    from ecgmeta.judges.client import LLMClient

    cl = LLMClient.__new__(LLMClient)
    cl.structured_output = "none"
    (rq,) = R.ReportScore()._requests([C], [REF])
    with pytest.raises(ValueError, match="structured_output 'none'"):
        cl.check_requests([rq])
    cl.check_requests(R.GEMGrounded()._requests([C], [REF]))  # plain requests are fine
    cl.structured_output = "response_format"
    cl.check_requests([rq])
    assert cl.structured_mode(rq) == "json_object"


def test_reconstructions_are_labelled_and_originals_are_not():
    from ecgmeta.experiments.common import RECONSTRUCTED

    assert R.CEF1.reconstruction and R.DeepECGTokJudge.reconstruction
    for cls in (R.ReportScore, R.GEMGrounded, R.ECGLLMRubric):
        assert cls.original and not cls.reconstruction
    assert {"ce_f1", "deepecgtok"} <= RECONSTRUCTED and not RECONSTRUCTED & {"report_score", "gem_grounded",
                                                                                "ecg_llm", "crimson"}


# ---------------------------------------------------------------- #14 CRIMSON (vendored original)
def _scorer(responses=None):
    cls = T.crimson_class()
    s = cls.__new__(cls)
    s.api, s.model_name = "vllm", cls.DEFAULT_HF_MODEL
    if responses is not None:
        s._chat_completion_batch = lambda prompts, batch_size=1: list(responses)
    return s


def test_crimson_is_the_vendored_package_with_the_pinned_model():
    cls = T.crimson_class()
    assert sys.modules["CRIMSON"].__file__.startswith(str(T.CRIMSON_DIR))
    spec = models()["transfer_metrics"]["crimson"]
    assert cls.DEFAULT_HF_MODEL == spec["hf_id"] == "rajpurkarlab/medgemma-4b-it-crimson"
    assert spec["revision"] == "02e8a99bb55fe427bab965222c0c60ee0e76b125"
    src = (T.CRIMSON_DIR / "CRIMSON" / "generate_score.py").read_text(encoding="utf-8")
    # what CRIMSONScore(api="vllm") passes, which CRIMSONMetric reproduces (dtype aside)
    assert f'dtype="{T.CRIMSON_UPSTREAM_DTYPE}",\n                max_model_len={T.CRIMSON_MAX_MODEL_LEN},' in src
    assert f"temperature={T.CRIMSON_TEMPERATURE}," in src and cls.DEFAULT_MAX_NEW_TOKENS == 8192
    assert src.count('"You are an expert radiology evaluator that assesses the accuracy of radiology reports."') == 5


def test_crimson_prompt_leaves_out_the_guidelines_for_the_default_model():
    p = _scorer()._build_evaluation_prompt(REF, C)
    from CRIMSON.prompt_parts import build_prompt  # the vendored module, loaded by crimson_class()

    assert p == build_prompt(REF, C, include_significance_examples=False, include_attribute_guidelines=False,
                             include_context_guidelines=False)
    assert p != build_prompt(REF, C)
    assert p.index(f"Reference Findings (Ground Truth):\n{REF}") < p.index(f"Predicted Findings (Candidate):\n{C}")


def test_crimson_formula():
    ev = {"reference_findings": [{"id": "R1", "clinical_significance": "urgent"},
                                 {"id": "R2", "clinical_significance": "actionable_not_urgent"}],
          "predicted_findings": [{"id": "P1", "clinical_significance": "urgent"},
                                 {"id": "P2", "clinical_significance": "not_actionable_not_urgent"}],
          "matched_findings": [{"ref_id": "R1", "pred_id": "P1"}],
          "errors": {"false_findings": ["P2"], "missing_findings": ["R2"], "attribute_errors": []}}
    res = _scorer()._calculate_crimson(ev)
    assert res["metrics"]["N_G"] == pytest.approx(1.5) and res["metrics"]["correct"] == pytest.approx(1.0)
    assert res["crimson_score"] == pytest.approx((1.0 - 0.25) / 1.5)


def test_crimson_metric_scores_and_keeps_unparsable_answers():
    perfect = json.dumps({"reference_findings": [{"id": "R1", "clinical_significance": "urgent"}],
                          "predicted_findings": [{"id": "P1", "clinical_significance": "urgent"}],
                          "matched_findings": [{"ref_id": "R1", "pred_id": "P1"}],
                          "errors": {"false_findings": [], "missing_findings": [], "attribute_errors": []}})
    m = T.CRIMSONMetric(dtype="float32", tensor_parallel_size=2)
    m._scorer = _scorer([perfect, "no json here"])
    good, bad = m.score_batch([C, C], [REF, REF])
    assert good.score == 1.0 and good.raw["response"] == perfect and good.raw["error_counts"]["false_findings"] == 0
    assert bad.score is None and bad.raw["response"] == "no json here" and "error" in bad.raw
    assert good.meta["dtype"] == "float32"


def test_crimson_config_records_the_dtype_deviation_and_versions():
    cfg = T.CRIMSONMetric(dtype="float32", tensor_parallel_size=2).config()
    assert cfg["dtype"] == "float32" and cfg["dtype_upstream"] == "bfloat16" and cfg["include_guidelines"] is False
    assert cfg["tensor_parallel_size"] == 2 and set(cfg["versions"]) == {"transformers", "vllm", "torch"}
    assert cfg["revision"] == models()["transfer_metrics"]["crimson"]["revision"]
    assert T.CRIMSONMetric(dtype="bfloat16").config()["dtype"] == "bfloat16"
    assert T.vllm_dtype("float32") == "float32"


T4 = ("Tesla T4", 14.6, (7, 5))
L4 = ("NVIDIA L4", 22.0, (8, 9))
GOOD_VERSIONS = {"transformers": "5.5.1", "vllm": "0.20.0", "torch": "2.10.0"}


@pytest.mark.parametrize("dtype, tp, gpus, versions, problem", [
    ("bfloat16", 1, [L4], GOOD_VERSIONS, None),                    # the package's own setup
    ("float32", 2, [T4, T4], GOOD_VERSIONS, None),                 # Kaggle 2xT4
    ("float32", 1, [L4], GOOD_VERSIONS, None),
    ("float32", 1, [T4], GOOD_VERSIONS, "float32 needs"),          # ~14.5 GiB of weights on one 16 GB T4
    ("float16", 1, [T4], GOOD_VERSIONS, "float16"),                # vLLM refuses float16 for gemma3_text
    ("bfloat16", 1, [T4], GOOD_VERSIONS, "compute capability"),
    ("float32", 2, [T4], GOOD_VERSIONS, "visible GPUs"),
    ("bfloat16", 1, [L4], {**GOOD_VERSIONS, "transformers": "4.57.1"}, "transformers"),  # RoPE x8 lost or crash
    ("bfloat16", 1, [L4], {**GOOD_VERSIONS, "vllm": "0.11.2"}, "vllm"),
    ("bfloat16", 1, [L4], {**GOOD_VERSIONS, "vllm": None}, "vllm"),
])
def test_crimson_refuses_setups_that_cannot_run_like_the_package(dtype, tp, gpus, versions, problem):
    bad = T.check_crimson_runtime(dtype, tp, versions=versions, gpus=gpus)
    if problem is None:
        assert bad == []
    else:
        assert len(bad) == 1 and problem in bad[0]


def test_crimson_auto_dtype_is_never_float16(monkeypatch):
    import types

    for cc, want in (((7, 5), "float32"), ((8, 0), "bfloat16")):
        cuda = types.SimpleNamespace(is_available=lambda: True, get_device_capability=lambda i, cc=cc: cc)
        monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
        assert T.vllm_dtype("auto") == want


# ---------------------------------------------------------------- wiring
def _run_metric_script():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    try:
        spec = importlib.util.spec_from_file_location("run_metric_11", REPO_ROOT / "scripts" / "11_run_metric.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(REPO_ROOT / "scripts"))
    return mod


def test_metric_groups_and_constructor_arguments():
    from ecgmeta.metrics import all_metrics
    from ecgmeta.metrics.base import REGISTRY

    groups = _run_metric_script().GROUPS
    assert all(n in REGISTRY for g in groups.values() for n in g)
    assert "crimson" in groups["transfer"] and "crimson" not in groups["rubrics"]
    assert set(all_metrics.FINAL_METRICS) <= set(REGISTRY) and "crimson" in all_metrics.FINAL_METRICS
    assert set(all_metrics.LLM_JUDGE_RUBRICS_E5) == set(groups["rubrics"])  # E5 = #8-#12 (plan, E5)
    for n in ("report_score", "ce_f1", "ecgjudge", "single_same_budget"):
        assert REGISTRY[n].uses_backbone, n
    for n in ("green", "ratescore", "crimson"):
        assert not REGISTRY[n].uses_backbone, n  # GREEN(backbone=...) would raise TypeError
    assert REGISTRY["crimson"].in_process_vllm
