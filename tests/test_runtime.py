"""GPU runtime policy (src/ecgmeta/runtime.py), client namespaces, runner provenance and io_utils session files.
Everything offline: no GPU, no vLLM, no network (fake fetchers and fake clients)."""
from __future__ import annotations

import copy
import csv
import json
import sys
import types

import pandas as pd
import pytest

from ecgmeta import runtime as R
from ecgmeta.config import models

V = "0.32.0"
RULES_WITH = "## 16. Sai lệch so với kế hoạch\n| 07/12 | D-fp16-main | lý do | ảnh hưởng |\n## 17. x\n"


def _plan(section, key, profile, env=None, vllm=V, gpus=None, mcfg=None, profiles=None, purpose="run", rules=""):
    return R.plan(section, key, profile, purpose=purpose, vllm_version=vllm, env=env or {}, rules_text=rules,
                  mcfg=mcfg, profiles=profiles, visible_gpus=gpus)


def _rules(p) -> list[str]:
    return [r.split(":", 1)[0] for r in p["refusals"]]


# ---------------------------------------------------------------- profiles file
def test_profiles_file_is_complete_and_regexes_are_anchored():
    profs = R.load_profiles()["profiles"]
    assert {"kaggle_2xt4", "colab_t4", "colab_l4", "colab_a100_40", "colab_a100_80"} <= set(profs)
    for name, p in profs.items():
        missing = [k for k in R.REQUIRED_PROFILE_KEYS if k not in p]
        assert not missing, (name, missing)
        assert p["gpu_name_regex"].startswith("^"), name
    assert profs["colab_a100_80"]["gpu_family"] == profs["colab_a100_40"]["gpu_family"] == "a100"  # YAML merge
    assert not profs["kaggle_2xt4"]["bf16"] and profs["kaggle_2xt4"]["gpu_count"] == 2
    # every served model has memory facts (R6 checked, not skipped)
    for s, k in [("judges", j) for j in models()["judges"]] + [("rewriters", "main"), ("rewriters", "third_family")]:
        assert R.model_facts(s, k).get("kv_kib_per_tok"), (s, k)


def test_models_yaml_has_explicit_dtypes_and_families():
    m = models()
    for k, j in m["judges"].items():
        assert j["dtype"] not in (None, "auto") and "tensor_parallel_size" in j, k
    for k in ("main", "third_family"):
        assert m["rewriters"][k]["dtype"] == "float16"
    assert m["transfer_metrics"]["green"]["family"] == "llama"
    assert m["transfer_metrics"]["crimson"]["family"] == "gemma"
    assert m["transfer_metrics"]["crimson"]["dtype"] == "bfloat16"


# ---------------------------------------------------------------- canonical combinations pass
@pytest.mark.parametrize("section, key, profile, gpus", [
    ("judges", "main", "colab_a100_40", 1), ("judges", "main", "colab_a100_80", 1),
    ("judges", "q14b_8bit", "colab_a100_40", 1), ("judges", "q14b_4bit", "colab_a100_40", 1),
    ("judges", "q30b_4bit", "colab_a100_40", 1), ("judges", "medgemma27b_4bit", "colab_a100_40", 1),
    ("rewriters", "main", "kaggle_2xt4", 2), ("rewriters", "third_family", "kaggle_2xt4", 2),
    ("rewriters", "main", "colab_l4", 1), ("rewriters", "main", "colab_a100_40", 1),
    ("transfer_metrics", "crimson", "colab_l4", 1), ("transfer_metrics", "crimson", "colab_a100_40", 1),
])
def test_canonical_combinations_pass(section, key, profile, gpus):
    p = R.check_serve(section, key, profile, vllm_version=V, env={}, rules_text="", visible_gpus=gpus)
    assert p["refusals"] == [] and p["numerics"].endswith(f"/vllm{V}/{p['gpu_family']}")


def test_numerics_class_separates_gpu_families_and_kernels():
    assert _plan("judges", "q14b_8bit", "colab_a100_40")["numerics"] == "bfloat16/fp8-w8a16/vllm0.32.0/a100"
    assert _plan("judges", "q14b_8bit", "colab_l4")["quant_scheme"] == "fp8-w8a8"
    assert _plan("judges", "q14b_4bit", "kaggle_2xt4")["quant_scheme"] == "awq-marlin-fp16acc"
    assert _plan("judges", "q30b_4bit", "colab_a100_40")["quant_scheme"] == "gptq-marlin"
    a, b = _plan("rewriters", "main", "kaggle_2xt4"), _plan("rewriters", "main", "colab_a100_40")
    assert a["dtype"] == b["dtype"] == "float16" and a["numerics"] != b["numerics"]
    assert a["tensor_parallel_size"] == 2 and b["tensor_parallel_size"] == 1  # 'auto' = GPUs of the profile


# ---------------------------------------------------------------- each refusal rule
def test_r1_family_not_allowed():
    assert "R1" in _rules(_plan("rewriters", "main", "colab_h100"))
    assert "R1" in _rules(_plan("transfer_metrics", "crimson", "kaggle_2xt4"))


def test_r2_bf16_without_bf16():
    m = copy.deepcopy(models())
    m["rewriters"]["main"]["dtype"] = "bfloat16"
    assert _rules(_plan("rewriters", "main", "kaggle_2xt4", mcfg=m, gpus=2)) == ["R2"]


def test_r3_fp8_and_r4_bnb_on_turing():
    m = copy.deepcopy(models())
    m["rewriters"]["main"]["quantization"] = "fp8"
    assert "R3" in _rules(_plan("rewriters", "main", "kaggle_2xt4", mcfg=m))
    assert "R3" in _rules(_plan("judges", "q14b_8bit", "kaggle_2xt4"))
    m["rewriters"]["main"]["quantization"] = "bitsandbytes"
    assert "R4" in _rules(_plan("rewriters", "main", "kaggle_2xt4", mcfg=m))
    assert "R4" in _rules(_plan("judges", "medgemma27b_4bit", "kaggle_2xt4"))


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_r5_gemma_only_bf16(dtype):
    m = copy.deepcopy(models())
    m["transfer_metrics"]["crimson"]["dtype"] = dtype
    assert "R5" in _rules(_plan("transfer_metrics", "crimson", "colab_a100_40", mcfg=m))


def test_r6_kv_cache_too_small():
    assert _rules(_plan("rewriters", "main", "colab_t4")) == ["R6"]  # 15 GiB of weights on one T4
    assert "R6" not in _rules(_plan("rewriters", "main", "colab_l4"))  # ~28k tokens >= 1 x 8192 (review fix)


def test_r7_deviation_needs_registration_and_a_rules_row():
    env = {"ECGMETA_ALLOW_DEVIATION": "D-fp16-main"}
    p = _plan("judges", "main", "kaggle_2xt4", env=env, gpus=2, rules=RULES_WITH)
    assert p["refusals"] == [] and p["numerics"] == "float16/none/vllm0.32.0/t4" and p["deviation"] == "D-fp16-main"
    assert "R7" in _rules(_plan("judges", "main", "kaggle_2xt4", env=env, gpus=2, rules="## 16. x\n| |\n"))
    assert _plan("judges", "main", "kaggle_2xt4", env=env, gpus=2, rules="", purpose="bench")["refusals"] == []
    assert "R7" in _rules(_plan("judges", "main", "kaggle_2xt4", env={"ECGMETA_ALLOW_DEVIATION": "D-nope"}))
    # a deviation for another model does not apply
    assert _plan("judges", "main", "colab_a100_40", env={"ECGMETA_ALLOW_DEVIATION": "D-fp16-main"},
                 rules="")["deviation"] == "D-fp16-main"
    assert _plan("rewriters", "main", "kaggle_2xt4", env=env)["deviation"] is None


def test_r8_judges_on_the_e5_family_only():
    for key in models()["judges"]:
        assert "R8" in _rules(_plan("judges", key, "colab_l4")), key
    env = {"ECGMETA_E5_GPU_FAMILY": "h100"}
    assert _plan("judges", "main", "colab_h100", env=env)["refusals"] == []
    assert "R8" in _rules(_plan("judges", "main", "colab_a100_40", env=env))
    assert "R8" in _rules(_plan("judges", "main", "colab_a100_40", env={"ECGMETA_E5_GPU_FAMILY": "l4"}))


def test_r9_tensor_parallel():
    assert _rules(_plan("rewriters", "main", "kaggle_2xt4", gpus=1)) == ["R9"]
    profiles = copy.deepcopy(R.load_profiles())
    profiles["model_specs"]["rewriters.main"]["num_attention_heads"] = 33
    assert "R9" in _rules(_plan("rewriters", "main", "kaggle_2xt4", profiles=profiles))


def test_r10_flashinfer_sampler_on_turing():
    profiles = copy.deepcopy(R.load_profiles())
    profiles["profiles"]["kaggle_2xt4"]["env"] = {}
    env = {"VLLM_USE_FLASHINFER_SAMPLER": "1"}
    assert "R10" in _rules(_plan("rewriters", "main", "kaggle_2xt4", env=env, profiles=profiles))
    assert "R10" not in _rules(_plan("rewriters", "main", "kaggle_2xt4", env=env))  # profile forces 0
    assert "R10" not in _rules(_plan("rewriters", "main", "colab_l4", env=env))


def test_r11_pinned_vllm():
    assert "R11" in _rules(_plan("judges", "main", "colab_a100_40", vllm="0.34.0"))
    assert "R11" in _rules(_plan("judges", "main", "colab_a100_40", vllm="0.33.0"))
    assert _plan("judges", "main", "colab_a100_40", vllm="0.33.0",
                 env={"ECGMETA_VLLM_FALLBACK": "0.33.0"})["refusals"] == []
    assert _plan("judges", "medgemma27b_4bit", "colab_a100_40", vllm="0.27.1")["refusals"] == []
    assert "R11" in _rules(_plan("judges", "main", "colab_a100_40", vllm="0.27.1"))


def test_auto_dtype_is_refused_and_check_serve_raises():
    m = copy.deepcopy(models())
    m["judges"]["q30b_4bit"]["dtype"] = "auto"
    assert any("explicit" in r for r in _plan("judges", "q30b_4bit", "colab_a100_40", mcfg=m)["refusals"])
    with pytest.raises(R.RefusedCombo, match="R8"):
        R.check_serve("judges", "main", "colab_l4", vllm_version=V, env={}, rules_text="", visible_gpus=None)


# ---------------------------------------------------------------- names, serve command
def test_served_name_round_trip():
    s = R.served_name("Qwen/Qwen3-8B", "b968826d9c46", "bfloat16/none/vllm0.32.0/a100", "srv-1")
    assert s == "Qwen/Qwen3-8B@b968826d+bfloat16_none_vllm0.32.0_a100+srv-1"
    assert R.ns_of(s) == "Qwen/Qwen3-8B@b968826d+bfloat16_none_vllm0.32.0_a100" and R.server_id_of(s) == "srv-1"
    assert R.server_id_of("Qwen/Qwen3-8B") is None and R.ns_of("Qwen/Qwen3-8B") == "Qwen/Qwen3-8B"


def test_serve_args_are_explicit_and_deduplicated(monkeypatch):
    monkeypatch.delenv("ECGMETA_ENFORCE_EAGER", raising=False)
    a = R.serve_args(_plan("judges", "q14b_8bit", "colab_a100_40"), "srv-1", 8001)
    assert a[0] == "Qwen/Qwen3-14B" and a.count("--quantization") == 1 and "auto" not in a
    assert a[a.index("--dtype") + 1] == "bfloat16" and a[a.index("--tensor-parallel-size") + 1] == "1"
    assert a[a.index("--port") + 1] == "8001"
    assert a[a.index("--revision") + 1] == models()["judges"]["q14b_8bit"]["revision"]
    t = R.serve_args(_plan("rewriters", "third_family", "kaggle_2xt4"), "srv-2")
    assert t[t.index("--attention-backend") + 1] == "TRITON_ATTN" and t[t.index("--tokenizer-mode") + 1] == "mistral"
    assert t[t.index("--tensor-parallel-size") + 1] == "2" and "--quantization" not in t
    g = R.serve_args(_plan("judges", "q30b_4bit", "colab_a100_40"), "srv-3")
    assert "--quantization" not in g  # GPTQ is read from the checkpoint
    w = R.serve_args(_plan("judges", "q14b_4bit", "colab_a100_40"), "srv-4")
    assert "--quantization" not in w  # AWQ too: an explicit 'awq' could force the non-Marlin kernel
    b = R.serve_args(_plan("judges", "medgemma27b_4bit", "colab_a100_40"), "srv-5")
    assert b.count("--quantization") == 1 and b[b.index("--quantization") + 1] == "bitsandbytes"
    assert R._dedup_extra(["--quantization", "fp8", "--foo"], {"--quantization"}) == ["--foo"]
    assert R.serve_env_lines(R.get_profile("kaggle_2xt4")) == [
        "export VLLM_USE_FLASHINFER_SAMPLER=0", "export VLLM_WORKER_MULTIPROC_METHOD=spawn"]


# ---------------------------------------------------------------- detection
def _gpu(name, n=1, cc=7.5):
    return [{"name": name, "memory_mib": 15360, "compute_cap": cc, "driver": "580.1"}] * n


def test_detect_profile():
    assert R.detect_profile(_gpu("Tesla T4", 2), "kaggle", env={}) == "kaggle_2xt4"
    assert R.detect_profile(_gpu("Tesla T4", 1), "colab", env={}) == "colab_t4"
    assert R.detect_profile(_gpu("NVIDIA A100-SXM4-40GB", cc=8.0), "colab", env={}) == "colab_a100_40"
    assert R.detect_profile(_gpu("NVIDIA L4", cc=8.9), "colab", env={}) == "colab_l4"
    with pytest.raises(R.RefusedCombo):
        R.detect_profile(_gpu("NVIDIA L40S", cc=8.9), "colab", env={})  # anchored regex
    with pytest.raises(R.RefusedCombo, match="does not match"):
        R.detect_profile(_gpu("Tesla T4", 2), "kaggle", env={"ECGMETA_PROFILE": "colab_a100_40"})
    with pytest.raises(R.RefusedCombo):
        R.detect_profile([], "colab", env={})


def test_detect_gpus_parses_nvidia_smi():
    class Out:
        returncode, stdout = 0, "Tesla T4, 15360, 7.5, 580.82.07\nTesla T4, 15360, 7.5, 580.82.07\n"

    g = R.detect_gpus(lambda *a, **k: Out())
    assert len(g) == 2 and g[0]["compute_cap"] == 7.5 and g[0]["driver"] == "580.82.07"

    def boom(*a, **k):
        raise FileNotFoundError

    assert R.detect_gpus(boom) is None


# ---------------------------------------------------------------- secrets
def test_safe_env_never_records_tokens():
    tok = "hf_" + "a" * 34
    env = {"HF_TOKEN": tok, "HUGGING_FACE_HUB_TOKEN": tok, "VLLM_API_KEY": "x", "ECGMETA_PROFILE": "colab_t4",
           "VLLM_USE_FLASHINFER_SAMPLER": "0", "HF_HOME": "/content/hf", "PATH": "/usr/bin",
           "ECGMETA_NOTE": f"token {tok}"}
    s = R.safe_env(env)
    assert set(s) == {"ECGMETA_PROFILE", "VLLM_USE_FLASHINFER_SAMPLER", "HF_HOME", "ECGMETA_NOTE"}
    assert tok not in json.dumps(s) and "hf_***" in s["ECGMETA_NOTE"]
    assert R.contains_secret(f"x {tok}") and not R.contains_secret("hf_short")


def test_manifest_writer_refuses_tokens_and_overwrites(tmp_path):
    R._write_json_new(tmp_path / "a.json", {"x": 1})
    with pytest.raises(FileExistsError):
        R._write_json_new(tmp_path / "a.json", {"x": 2})
    with pytest.raises(RuntimeError, match="token"):
        R._write_json_new(tmp_path / "b.json", {"cmd": "hf_" + "b" * 36})
    assert not (tmp_path / "b.json").exists()


# ---------------------------------------------------------------- manifests (fake server, no network)
LOG = """INFO Initializing a V1 LLM engine (v0.32.0) with config: model='Qwen/Qwen3-8B', dtype=torch.bfloat16,
 max_seq_len=8192, quantization=None, enforce_eager=False
INFO Using FLASH_ATTN attention backend
INFO GPU KV cache size: 133,456 tokens
"""


def _manifest(sandbox, profile="colab_a100_40", key="main", server_id="srv-t", log_text=LOG, **over):
    p = R.check_serve("judges", key, profile, vllm_version=V, env={}, rules_text="", visible_gpus=None)
    log = sandbox / "vllm.log"
    log.write_text(log_text, encoding="utf-8")
    path = R.write_server_manifest(p, server_id, 8000, str(log), ["vllm", "serve", *R.serve_args(p, server_id)],
                                   gpus=_gpu("NVIDIA A100-SXM4-40GB", cc=8.0))
    man = json.loads(path.read_text(encoding="utf-8"))
    man.update(over)
    path.write_text(json.dumps(man), encoding="utf-8")
    return man


def _fetch_for(served, version=V):
    def fetch(url):
        if url.endswith("/models"):
            return {"data": [{"id": served}]}
        if url.endswith("/version"):
            return {"version": version}
        raise AssertionError(url)

    return fetch


def test_server_manifest_finalize_and_verify(sandbox, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    man = _manifest(sandbox)
    assert man["command"][:2] == ["vllm", "serve"] and "--dtype" in man["command"]
    assert R.server_manifest("http://localhost:8000/v1", fetch=_fetch_for(man["served_name"]))["finalized"] is False
    path, bad = R.finalize_manifest("srv-t", 8000, fetch=_fetch_for(man["served_name"]))
    assert bad == [] and json.loads(path.read_text())["kv_cache_tokens"] == 133456
    live = R.server_manifest("http://localhost:8000/v1", fetch=_fetch_for(man["served_name"]))
    assert live["finalized"] and live["resolved"]["attention_backend"] == "FLASH_ATTN"
    rt = R.verify_manifest(live, "judges", "main")
    assert rt == {"numerics": "bfloat16/none/vllm0.32.0/a100", "dtype": "bfloat16", "quant_scheme": "none",
                  "vllm": V, "gpu_family": "a100"}
    with pytest.raises(R.RefusedCombo, match="not judges.q30b_4bit|serves judges.main"):
        R.verify_manifest(live, "judges", "q30b_4bit")
    assert R.server_manifest("http://x/v1", fetch=lambda u: {"data": [{"id": "Qwen/Qwen3-8B"}]}) is None


def test_finalize_reports_contradictions(sandbox):
    man = _manifest(sandbox, server_id="srv-bad", log_text=LOG.replace("bfloat16", "float16"))
    _, bad = R.finalize_manifest("srv-bad", 8000, fetch=_fetch_for(man["served_name"], version="0.33.0"))
    assert any("dtype" in b for b in bad) and any("vLLM" in b for b in bad)
    live = R.load_server_manifest("srv-bad")
    with pytest.raises(R.RefusedCombo, match="contradict"):
        R.verify_manifest(live, "judges", "main")


def test_verify_refuses_unfinalized_and_tampered_numerics(sandbox):
    man = _manifest(sandbox, server_id="srv-u")
    with pytest.raises(R.RefusedCombo, match="not finalized"):
        R.verify_manifest(R.load_server_manifest("srv-u"), "judges", "main")
    man2 = {**man, "finalized": True, "consistent": True, "numerics": "bfloat16/none/vllm0.32.0/l4"}
    with pytest.raises(R.RefusedCombo, match="numerics"):
        R.verify_manifest(man2, "judges", "main")
    with pytest.raises(R.RefusedCombo, match="bench"):
        R.verify_manifest({**man, "finalized": True, "consistent": True, "purpose": "bench"}, "judges", "main")


def test_parse_server_log_reads_the_engine_dtype_not_a_later_one():
    r = R.parse_server_log(LOG + "INFO sampler: logits dtype=torch.float32, quantization=fp8\n")
    assert r["dtype"] == "bfloat16" and r["quantization"] is None and r["kv_cache_tokens"] == 133456


def test_verify_refuses_a_profile_that_is_not_the_gpu(sandbox):
    man = _manifest(sandbox, server_id="srv-g")
    R.finalize_manifest("srv-g", 8000, fetch=_fetch_for(man["served_name"]))
    live = R.load_server_manifest("srv-g")
    assert R.verify_manifest(live, "judges", "main")["gpu_family"] == "a100"
    for over in ({"gpu_name": "NVIDIA L4"}, {"gpu_count": 2}, {"gpu_name": None}, {"profile": "nope"}):
        with pytest.raises(R.RefusedCombo):
            R.verify_manifest({**live, **over}, "judges", "main")


def test_cli_serve_args_checks_the_profile_against_this_machine(monkeypatch, capsys):
    monkeypatch.setattr(R, "detect_gpus", lambda *a, **k: _gpu("NVIDIA L4", cc=8.9))
    monkeypatch.setattr(R, "detect_platform", lambda: "colab")
    argv = ["serve-args", "--section", "judges", "--key", "main", "--profile", "colab_a100_40", "--vllm", V,
            "--server-id", "srv-c"]
    assert R.main(argv) == R.EXIT_REFUSED and "does not match" in capsys.readouterr().err
    monkeypatch.setattr(R, "detect_gpus", lambda *a, **k: _gpu("NVIDIA A100-SXM4-40GB", cc=8.0))
    assert R.main(argv) == 0 and "--dtype" in capsys.readouterr().out


def test_parse_server_log_kernels():
    r = R.parse_server_log("dtype=torch.float16, quantization=awq_marlin\n"
                           "Using MarlinLinearKernel for AWQMarlinLinearMethod\nUsing TRITON_ATTN attention backend\n")
    assert r["dtype"] == "float16" and r["quantization"] == "awq_marlin" and r["attention_backend"] == "TRITON_ATTN"
    assert r["kernels"] == ["MarlinLinearKernel for AWQMarlinLinearMethod"] and r["kv_cache_tokens"] is None
    man = {"dtype": "float16", "quant_scheme": "awq-marlin-fp16acc", "vllm": V}
    assert R.compare_resolved(man, r, V) == []
    assert R.compare_resolved({**man, "quant_scheme": "none"}, r, V)


def test_sessions_and_deadline(sandbox, monkeypatch):
    import datetime as dt

    monkeypatch.setenv("ECGMETA_SESSION", "colab-test")
    sid, p = R.write_session_start("smoke", "colab-test")
    s = json.loads(p.read_text(encoding="utf-8"))
    assert sid == "colab-test" and s["stage"] == "smoke" and "HF_TOKEN" not in s["env"]
    e = json.loads(R.write_session_end(sid, 0).read_text(encoding="utf-8"))
    assert e["exit_status"] == 0 and e["hours"] is not None
    now = dt.datetime(2026, 12, 10, 12, tzinfo=dt.timezone.utc)
    assert R.deadline_ok({}, now)
    assert R.deadline_ok({"ECGMETA_DEADLINE_UTC": "2026-12-10T13:00:00Z"}, now)
    assert not R.deadline_ok({"ECGMETA_DEADLINE_UTC": "2026-12-10T11:00:00Z"}, now)
    assert R.new_session_id("kaggle").startswith("kaggle-") and R.new_server_id().startswith("srv-")


def test_prefetch_files():
    mistral = ["config.json", "consolidated.safetensors", "model-00001-of-00003.safetensors",
               "model-00002-of-00003.safetensors", "model-00003-of-00003.safetensors", "model.safetensors.index.json",
               "params.json", "tokenizer.model.v3", "tokenizer_config.json", "README.md"]
    f = R.prefetch_files(mistral)
    assert "consolidated.safetensors" not in f and "model-00003-of-00003.safetensors" in f
    assert {"tokenizer.model.v3", "params.json", "model.safetensors.index.json"} <= set(f)
    green = ["config.json", "pytorch_model-00001-of-00002.bin", "pytorch_model.bin.index.json",
             "tokenization_chexagent.py", "chat_template.jinja", "tokenizer.model"]
    g = R.prefetch_files(green)
    assert {"tokenization_chexagent.py", "chat_template.jinja", "pytorch_model-00001-of-00002.bin"} <= set(g)


def test_cli_refusal_exit_code(capsys):
    rc = R.main(["check", "--section", "judges", "--key", "main", "--profile", "colab_l4", "--vllm", V])
    assert rc == R.EXIT_REFUSED and "R8" in capsys.readouterr().err


# ---------------------------------------------------------------- io_utils: session-scoped files
def test_timestamped_and_runs_are_session_scoped(sandbox, monkeypatch):
    from ecgmeta.config import PATHS
    from ecgmeta.io_utils import RUNS_COLUMNS, log_run, now_tag, runs_csv_path, timestamped

    monkeypatch.delenv("ECGMETA_SESSION", raising=False)
    assert now_tag().endswith("Z")
    a = timestamped(sandbox / "x")
    assert a.name.endswith("Z_local.jsonl")
    a.write_text("")
    assert timestamped(sandbox / "x") != a
    assert runs_csv_path() == PATHS.runs_csv
    log_run(task="t", dtype="bfloat16", numerics="n", unknown_field="u")
    with open(PATHS.runs_csv, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == RUNS_COLUMNS and rows[0]["dtype"] == "bfloat16" and "unknown_field" in rows[0]["notes"]
    monkeypatch.setenv("ECGMETA_SESSION", "kaggle-20261210T000000Z-ab12")
    assert timestamped(sandbox / "y").name.endswith("_kaggle-20261210T000000Z-ab12.jsonl")
    log_run(task="t2")
    p = runs_csv_path()
    assert p.parent.name == "runs" and p.exists() and p != PATHS.runs_csv


def test_log_run_keeps_an_older_header(sandbox, monkeypatch):
    from ecgmeta.config import PATHS
    from ecgmeta.io_utils import log_run

    monkeypatch.delenv("ECGMETA_SESSION", raising=False)
    PATHS.runs_csv.parent.mkdir(parents=True, exist_ok=True)
    PATHS.runs_csv.write_text("timestamp,task,notes\n2026-01-01,old,\n", encoding="utf-8")
    log_run(task="new", dtype="float16")
    with open(PATHS.runs_csv, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[1]) == ["timestamp", "task", "notes"] and "float16" in rows[1]["notes"]


# ---------------------------------------------------------------- client: namespaces and the log index
from ecgmeta.judges.client import LLMClient, Request, Response, client_for, run_collect  # noqa: E402


class NsLLM(LLMClient):
    def __init__(self, ns, answer="ok"):
        self.base_url, self.model, self.concurrency = "fake://", "fake", 4
        self.extra_body, self.structured_output = {}, "response_format"
        self.ns, self.server_id, self.answer, self.calls = ns, f"srv-{ns}", answer, 0

    async def _one(self, req, sem):
        self.calls += 1
        return Response(req.key, f"{self.answer}:{self.ns}", True, None, 3, 2, 0.0, "stop", req.meta)


def _reqs(n=3):
    return [Request(key=f"k{i}", messages=[{"role": "user", "content": f"q{i}"}]) for i in range(n)]


def test_cache_is_reused_only_within_a_namespace(tmp_path):
    a = NsLLM("A")
    assert len(a.run(_reqs(), log_dir=tmp_path)[0]) == 3
    rows = [json.loads(x) for f in tmp_path.glob("*.jsonl") for x in f.read_text().splitlines()]
    assert {r["ns"] for r in rows} == {"A"} and {r["server_id"] for r in rows} == {"srv-A"}
    assert a.run(_reqs(), log_dir=tmp_path)[0] == []           # same namespace: cached
    b = NsLLM("B")
    assert len(b.run(_reqs(), log_dir=tmp_path)[0]) == 3       # fp16 cache never serves a bf16 client
    legacy = NsLLM(None)
    got = run_collect(legacy, _reqs(), tmp_path, "x")
    assert legacy.calls == 3 and got["k0"]["output"] == "ok:None"
    again = NsLLM("A")
    got = run_collect(again, _reqs(4), tmp_path, "x")          # k0-k2 from the log of A, k3 new
    assert again.calls == 1 and got["k1"]["output"] == "ok:A" and got["k3"]["output"] == "ok:A"


def test_log_index_reads_only_new_bytes_and_skips_partial_lines(tmp_path):
    a = NsLLM("A")
    a.run(_reqs(2), log_dir=tmp_path)
    idx = a.log_index(tmp_path)
    assert set(idx.where) == {r.ckey for r in _reqs(2)}
    f = sorted(tmp_path.glob("*.jsonl"))[0]
    pos = idx.pos[f.name]
    extra = {"ckey": "zz", "ok": True, "ns": "A", "output": "late", "key": "z"}
    with open(f, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(extra)[:-3])                       # a line still being written
    assert "zz" not in a.log_index(tmp_path).where and idx.pos[f.name] == pos
    with open(f, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(extra)[-3:] + "\n")
    assert a.log_index(tmp_path).get("zz")["output"] == "late"


def test_client_defaults_and_client_for_checks_the_manifest(monkeypatch):
    bare = LLMClient.__new__(LLMClient)
    assert bare.ns is None and bare.server_id is None and bare.manifest is None and bare.expect is None
    spec = models()["judges"]["main"]
    man = {"section": "judges", "key": "main", "hf_id": spec["hf_id"], "revision": spec["revision"],
           "served_name": f"{spec['hf_id']}@x+bfloat16_none_vllm0.32.0_a100+srv-9", "server_id": "srv-9"}
    monkeypatch.setenv("ECGMETA_CONCURRENCY", "7")
    c = client_for("main", manifest=man)
    assert c.ns == f"{spec['hf_id']}@x+bfloat16_none_vllm0.32.0_a100" and c.model == man["served_name"]
    assert c.concurrency == 7 and c.extra_body["chat_template_kwargs"] == {"enable_thinking": False}
    with pytest.raises(RuntimeError, match="not judges.q30b_4bit"):
        client_for("q30b_4bit", manifest=man)
    with pytest.raises(RuntimeError, match="its model"):
        client_for("main", manifest={**man, "revision": "other"})
    monkeypatch.setattr("ecgmeta.runtime.server_manifest", lambda url: None)
    monkeypatch.delenv("ECGMETA_ALLOW_UNVERIFIED_SERVER", raising=False)
    with pytest.raises(RuntimeError, match="serve_vllm.sh"):
        client_for("main")
    monkeypatch.setenv("ECGMETA_ALLOW_UNVERIFIED_SERVER", "1")
    assert client_for("main").ns.startswith("unverified:")


def test_client_for_waits_for_finalize_and_refuses_contradictions(sandbox, monkeypatch):
    monkeypatch.setenv("ECGMETA_FINALIZE_WAIT_S", "0")
    man = _manifest(sandbox, server_id="srv-f")
    prelim = R.load_server_manifest("srv-f")
    with pytest.raises(RuntimeError, match="not finalized"):
        client_for("main", manifest=prelim)
    R.finalize_manifest("srv-f", 8000, fetch=_fetch_for(man["served_name"]))
    assert client_for("main", manifest=prelim).manifest["finalized"] is True   # re-read from outputs/servers
    bad = _manifest(sandbox, server_id="srv-x", log_text=LOG.replace("bfloat16", "float16"))
    R.finalize_manifest("srv-x", 8000, fetch=_fetch_for(bad["served_name"]))
    with pytest.raises(RuntimeError, match="contradicts its plan"):
        client_for("main", manifest=R.load_server_manifest("srv-x"))


# ---------------------------------------------------------------- runner: code hash, live runtime, mixed numerics
GOOD = json.dumps({"Diagnosis": {"Score": 8, "Explanation": "x"}, "Form": {"Score": 6, "Explanation": "y"},
                   "Rhythm": {"Score": 10, "Explanation": "z"}})


class ManLLM(NsLLM):
    def __init__(self, man):
        super().__init__(R.ns_of(man["served_name"]) if man else None, answer=GOOD)
        self.manifest = man

    async def _one(self, req, sem):
        self.calls += 1
        return Response(req.key, GOOD, True, None, 3, 2, 0.0, "stop", req.meta)


def _pairs():
    return pd.DataFrame({"pair_key": ["p1", "p2"], "cand": ["Sinus rhythm.", "Atrial fibrillation."],
                         "ref": ["Sinus rhythm.", "Sinus rhythm."], "split": ["dev", "dev"]})


def test_runner_hashes_the_live_numerics_and_refuses_mixing(sandbox, monkeypatch):
    from ecgmeta.metrics.runner import metric_dir, run_metric
    from ecgmeta.metrics.base import get_metric

    monkeypatch.delenv("ECGMETA_SESSION", raising=False)
    monkeypatch.delenv("ECGMETA_ALLOW_UNVERIFIED_SERVER", raising=False)
    man = _manifest(sandbox, server_id="srv-r")
    R.finalize_manifest("srv-r", 8000, fetch=_fetch_for(man["served_name"]))
    live = R.load_server_manifest("srv-r")
    out = run_metric("report_score", pairs=_pairs(), client=ManLLM(live))
    rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["prov"]["server_id"] == "srv-r" and rows[0]["prov"]["gpu"] == "NVIDIA A100-SXM4-40GB"
    d = metric_dir(get_metric("report_score"))
    (cfg_file,) = d.glob("config_*.json")
    cfg = json.loads(cfg_file.read_text())
    assert cfg["runtime"]["numerics"] == "bfloat16/none/vllm0.32.0/a100"
    assert {"ecgmeta/judges/rubrics.py", "ecgmeta/judges/client.py"} <= set(cfg["code"]["files"])
    assert not any(f.endswith(("io_utils.py", "runner.py", "runtime.py")) for f in cfg["code"]["files"])
    with open(sandbox / "outputs" / "runs.csv", newline="", encoding="utf-8") as fh:
        run = list(csv.DictReader(fh))[-1]
    assert run["numerics"] == cfg["runtime"]["numerics"] and run["server_id"] == "srv-r" and run["concurrency"] == "4"
    assert run["dtype"] == "bfloat16" and json.loads(run["server_args"])[:2] == ["vllm", "serve"]
    # same variant, other numerics class -> refused
    other = {**live, "numerics": "bfloat16/none/vllm0.32.0/h100", "profile": "colab_h100",
             "gpu_family": "h100", "gpu_name": "NVIDIA H100 80GB HBM3", "env": {"ECGMETA_E5_GPU_FAMILY": "h100"}}
    with pytest.raises(RuntimeError, match="MIXED NUMERICS"):
        run_metric("report_score", pairs=_pairs(), client=ManLLM(other))
    with pytest.raises(RuntimeError, match="no server manifest"):
        run_metric("report_score", pairs=_pairs(), client=ManLLM(None))


def test_scoring_code_hash_follows_content_not_line_endings(tmp_path, monkeypatch):
    from ecgmeta.metrics.base import Metric
    from ecgmeta.metrics.runner import scoring_code

    f = tmp_path / "fake_metric.py"
    mod = types.ModuleType("ecgmeta._fake_metric_mod")
    mod.__file__ = str(f)
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    cls = type("FakeM", (Metric,), {"__module__": mod.__name__})
    mod.FakeM = cls
    f.write_bytes(b"def score():\n    return 1\n")
    a = scoring_code(cls())
    f.write_bytes(b"def score():\r\n    return 1\r\n")
    assert scoring_code(cls())["sha"] == a["sha"]
    f.write_bytes(b"def score():\n    return 2\n")
    assert scoring_code(cls())["sha"] != a["sha"]
