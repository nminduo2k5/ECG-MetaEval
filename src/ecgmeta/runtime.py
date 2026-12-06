"""GPU runtime policy and provenance: which model may be served on which GPU, with which numerics (infra plan §1-2).

Two files:
* configs/models.yaml (frozen at `rules-frozen`): per model `dtype`, `quantization`, `tensor_parallel_size`,
  allowed `gpu_families`, `vllm_versions`; the `runtime:` block (vLLM version, E5 GPU family, registered deviations).
  Together they define the numerics class.
* env/gpu_profiles.yaml (not frozen): operational facts per platform/GPU (usable VRAM, overhead, max_num_seqs,
  attention backend, env vars) and memory facts per model. Calibrating it never changes a numerics class.

numerics = "<dtype>/<quant_scheme>/vllm<version>/<gpu_family>", e.g. "bfloat16/fp8-w8a16/vllm0.32.0/a100".
GPU kernels differ by family (FA2 vs FA3, fp8 W8A16 vs W8A8, Marlin FP16 accumulation on Turing), so the family is
part of the class. The class enters the config hash of every metric scored on a served backbone (metrics/runner.py)
and the cache namespace of the LLM client (judges/client.py): outputs of two classes never mix.

Refusal rules of `check_serve` (exit code 3):
  R1  GPU family not allowed for the model (models.yaml gpu_families, or a registered deviation's)
  R2  bfloat16 on a GPU without bf16 (T4)
  R3  fp8 on compute capability < 8.0
  R4  bitsandbytes on compute capability < 8.0
  R5  Gemma family in float16 (vLLM refuses: numerical instability) or float32 (does not fit / Triton shared memory)
  R6  KV cache smaller than kv_min_factor x max_model_len tokens (memory formula of the plan §1.3)
  R7  a deviation (ECGMETA_ALLOW_DEVIATION=<id>) not registered in models.yaml or without a row in RULES.md §16
      (purpose "bench": registration suffices; bench outputs never enter outputs/raw)
  R8  a judge (every judge is an E5 backbone, main/run0 included) off the E5 GPU family
  R9  tensor_parallel_size larger than the visible GPUs, or not dividing the attention heads
  R10 VLLM_USE_FLASHINFER_SAMPLER=1 on compute capability < 8.0
  R11 installed vLLM version not the pinned one (ECGMETA_VLLM_FALLBACK=<models.yaml vllm_fallback> allows that one)

The server manifest outputs/servers/<server_id>.json (written by scripts/serve_vllm.sh before `vllm serve`) holds
the exact serve command, vLLM version, profile, GPU and session; <server_id>.final.json adds what the running server
resolved (dtype, attention backend, kernels, KV cache size, /version). Environment variables are recorded through an
allowlist only (`safe_env`): HF_TOKEN and anything named like a secret never reach a file or a log.

CLI (scripts/serve_vllm.sh, GPU notebooks):
    python -m ecgmeta.runtime detect                              # profile name of this machine
    python -m ecgmeta.runtime session-start [--stage S]           # prints a new session id, writes its manifest
    python -m ecgmeta.runtime session-end --session ID --status N
    python -m ecgmeta.runtime check --section judges --key main [--profile P] [--purpose bench]
    python -m ecgmeta.runtime expect --section judges --key main --profile colab_a100_40 [--vllm 0.32.0]
    python -m ecgmeta.runtime serve-args --section S --key K --profile P --server-id ID [--port N]
    python -m ecgmeta.runtime serve-env --profile P
    python -m ecgmeta.runtime prefetch --section S --key K
    python -m ecgmeta.runtime write-manifest --section S --key K --profile P --server-id ID --port N --log F -- CMD
    python -m ecgmeta.runtime finalize-manifest --server-id ID --port N [--wait 1800] [--kill-pid PID]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import secrets
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping

import yaml

from .config import PATHS, REPO_ROOT, models
from .io_utils import detect_platform, git_commit, now_tag, session_id

PROFILES_PATH = REPO_ROOT / "env" / "gpu_profiles.yaml"
REQUIRED_PROFILE_KEYS = ("platform", "gpu_name_regex", "gpu_count", "gpu_family", "compute_capability", "vram_gib",
                         "bf16", "overhead_gib", "max_num_seqs")
QUANT_SCHEMES = ("none", "awq-marlin", "awq-marlin-fp16acc", "gptq-marlin", "gptq-marlin-fp16acc", "fp8-w8a8",
                 "fp8-w8a16", "bnb4")
EXIT_REFUSED, EXIT_MISMATCH = 3, 4

# ---------------------------------------------------------------- secrets
ENV_ALLOW_PREFIXES = ("ECGMETA_", "VLLM_", "NCCL_")
ENV_ALLOW_KEYS = frozenset({"CUDA_VISIBLE_DEVICES", "HF_HOME", "HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY",
                            "TRANSFORMERS_OFFLINE", "PYTORCH_CUDA_ALLOC_CONF", "TOKENIZERS_PARALLELISM"})
_SECRET_NAME = re.compile(r"TOKEN|SECRET|PASSW|KEY|CREDENTIAL|AUTH", re.I)
_SECRET_VALUE = re.compile(r"hf_[A-Za-z0-9]{30,}")


def scrub(text: str) -> str:
    """Mask anything that looks like a Hugging Face token."""
    return _SECRET_VALUE.sub("hf_***", str(text))


def safe_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Environment variables that may be recorded: an explicit allowlist, never a name that looks like a secret
    (HF_TOKEN, VLLM_API_KEY, ...), values scrubbed."""
    env = os.environ if env is None else env
    return {k: scrub(v) for k, v in sorted(env.items())
            if (k in ENV_ALLOW_KEYS or k.startswith(ENV_ALLOW_PREFIXES)) and not _SECRET_NAME.search(k)}


def contains_secret(text: str) -> bool:
    return bool(_SECRET_VALUE.search(text or ""))


class RefusedCombo(RuntimeError):
    def __init__(self, reasons: list[str]):
        self.reasons = list(reasons)
        super().__init__("refused:\n  - " + "\n  - ".join(self.reasons))


# ---------------------------------------------------------------- configuration
def load_profiles(path: Path | str | None = None) -> dict[str, Any]:
    with open(path or PROFILES_PATH, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def get_profile(name: str, profiles: dict | None = None) -> dict[str, Any]:
    profs = (profiles or load_profiles()).get("profiles") or {}
    if name not in profs:
        raise RefusedCombo([f"unknown GPU profile {name!r}; known: {sorted(profs)} (env/gpu_profiles.yaml)"])
    return profs[name]


def model_spec(section: str, key: str, mcfg: dict | None = None) -> dict[str, Any]:
    m = mcfg or models()
    try:
        return m[section][key]
    except (KeyError, TypeError):
        raise RefusedCombo([f"{section}.{key} is not in configs/models.yaml"]) from None


def model_facts(section: str, key: str, profiles: dict | None = None) -> dict[str, Any]:
    ms = (profiles or load_profiles()).get("model_specs") or {}
    return dict(ms.get(f"{section}.{key}") or ms.get(f"{section}.*") or {})


def policy(mcfg: dict | None = None) -> dict[str, Any]:
    return (mcfg or models()).get("runtime") or {}


def e5_gpu_family(mcfg: dict | None = None, env: Mapping[str, str] | None = None) -> str:
    """GPU family of every judge. ECGMETA_E5_GPU_FAMILY may pick one of the alternatives pre-registered in
    models.yaml (the whole of E5 then moves; it needs a RULES.md §16 row)."""
    env = os.environ if env is None else env
    pol = policy(mcfg)
    default = pol.get("e5_gpu_family", "a100")
    allowed = [default, *(pol.get("e5_gpu_family_alternatives") or [])]
    want = env.get("ECGMETA_E5_GPU_FAMILY") or default
    if want not in allowed:
        raise RefusedCombo([f"R8: ECGMETA_E5_GPU_FAMILY={want!r} is not one of {allowed} (configs/models.yaml)"])
    return want


def is_e5_judge(section: str, key: str, mcfg: dict | None = None) -> bool:
    m = mcfg or models()
    keys = {"main", *(m.get("e5_backbones") or []), *(m.get("e5_compression_pair") or [])}
    return section == "judges" and key in keys


def numerics_class(dtype: str, quant_scheme: str, vllm_version: str, gpu_family: str) -> str:
    return f"{dtype}/{quant_scheme}/vllm{vllm_version}/{gpu_family}"


def quant_scheme_for(spec: dict, prof: dict) -> tuple[str, str | None]:
    """(quant scheme, refusal or None). fp8 runs W8A8 on cc >= 8.9 and weight-only W8A16 on 8.0-8.6; Marlin on
    Turing accumulates in FP16 (suffix -fp16acc), a different class from Ampere and later."""
    q = str(spec.get("quantization") or "none").lower()
    cc = float(prof["compute_capability"])
    if q in ("none", ""):
        return "none", None
    if q == "fp8":
        if cc < 8.0:
            return "fp8-unsupported", f"R3: fp8 needs compute capability >= 8.0 (this GPU: {cc})"
        return ("fp8-w8a8" if cc >= 8.9 else "fp8-w8a16"), None
    if q in ("awq", "gptq"):
        return f"{q}-marlin" + ("-fp16acc" if cc < 8.0 else ""), None
    if q in ("bitsandbytes", "bnb4"):
        if cc < 8.0:
            return "bnb4", f"R4: bitsandbytes needs compute capability >= 8.0 (this GPU: {cc})"
        return "bnb4", None
    return q, f"unknown quantization {q!r} in configs/models.yaml"


def installed_vllm() -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("vllm")
    except PackageNotFoundError:
        return None


def installed_versions() -> dict[str, str | None]:
    from importlib.metadata import PackageNotFoundError, version

    out: dict[str, str | None] = {}
    for pkg in ("vllm", "torch", "transformers", "vllm-bnb-plugin"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


def active_deviation(section: str, key: str, purpose: str, mcfg: dict | None, env: Mapping[str, str],
                     rules_text: str | None, reasons: list[str]) -> dict | None:
    """The deviation named by ECGMETA_ALLOW_DEVIATION when it applies to this model (R7)."""
    did = env.get("ECGMETA_ALLOW_DEVIATION")
    if not did:
        return None
    devs = policy(mcfg).get("deviations") or {}
    dev = devs.get(did)
    if dev is None:
        reasons.append(f"R7: deviation {did!r} is not registered in configs/models.yaml runtime.deviations")
        return None
    if dev.get("model") != f"{section}.{key}":
        return None
    if purpose != "bench":
        from .guard import rules_section

        if rules_text is None:
            p = REPO_ROOT / "RULES.md"
            rules_text = p.read_text(encoding="utf-8") if p.exists() else ""
        if did not in rules_section(rules_text, 16):
            reasons.append(f"R7: deviation {did} has no row in RULES.md §16 "
                           "(only purpose=bench may use it unrecorded)")
    return {"id": did, **dev}


def kv_tokens(facts: dict, prof: dict, dtype: str, quant_scheme: str, tp: int, gpu_util: float) -> int | None:
    """KV-cache capacity in tokens (plan §1.3); None without memory facts for the model."""
    if not facts.get("weights_gib") or not facts.get("kv_kib_per_tok"):
        return None
    weights = float(facts["weights_gib"]) * (2.0 if dtype == "float32" and quant_scheme == "none" else 1.0)
    budget = float(prof["vram_gib"]) * gpu_util
    kv_gib = budget - weights / tp - float(prof["overhead_gib"])
    kv_per_tok = float(facts["kv_kib_per_tok"]) * (2.0 if dtype == "float32" else 1.0) / tp
    return max(0, int(kv_gib * 2 ** 20 / kv_per_tok))


def visible_gpu_count(env: Mapping[str, str] | None = None) -> int | None:
    env = os.environ if env is None else env
    gpus = detect_gpus()
    if gpus is None:
        return None
    cvd = env.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None and cvd.strip() != "":
        return min(len(gpus), len([x for x in cvd.split(",") if x.strip()]))
    return len(gpus)


def plan(section: str, key: str, profile_name: str, *, purpose: str = "run", vllm_version: str | None = None,
         env: Mapping[str, str] | None = None, rules_text: str | None = None, mcfg: dict | None = None,
         profiles: dict | None = None, visible_gpus: int | None = -1) -> dict[str, Any]:
    """Expected runtime of `section.key` on profile `profile_name`, with the list of refusals (empty = allowed).
    `vllm_version`: the server's version (manifest) or None for the installed one. `visible_gpus`: -1 detects,
    None skips the check."""
    env = os.environ if env is None else env
    mcfg = mcfg or models()
    profiles = profiles or load_profiles()
    prof = get_profile(profile_name, profiles)
    spec = model_spec(section, key, mcfg)
    facts = model_facts(section, key, profiles)
    vd = mcfg.get("vllm_defaults") or {}
    pol = policy(mcfg)
    reasons: list[str] = []
    notes: list[str] = []
    cc = float(prof["compute_capability"])

    dev = active_deviation(section, key, purpose, mcfg, env, rules_text, reasons)
    src = dev or spec
    dtype = str(src.get("dtype") or spec.get("dtype") or "")
    if not dtype or dtype == "auto":
        reasons.append(f"{section}.{key}: dtype must be explicit in configs/models.yaml (got {dtype or 'none'!r})")
    tp_raw = src.get("tensor_parallel_size", spec.get("tensor_parallel_size", 1))
    tp = int(prof["gpu_count"]) if str(tp_raw) == "auto" else int(tp_raw)

    # families: R1 (allow list), R8 (judges on the E5 family)
    family = prof["gpu_family"]
    if dev is not None:
        allowed, rule = list(dev.get("gpu_families") or []), "R1"
    elif is_e5_judge(section, key, mcfg) or section == "judges":
        try:
            allowed = [e5_gpu_family(mcfg, env)]
        except RefusedCombo as e:
            reasons.extend(e.reasons)
            allowed = []
        rule = "R8"
    else:
        allowed, rule = list(spec.get("gpu_families") or []), "R1"
    if family not in allowed:
        reasons.append(f"{rule}: {section}.{key} may not run on GPU family {family!r} (allowed: {allowed})"
                       + (f" under deviation {dev['id']}" if dev else ""))

    if dtype == "bfloat16" and not prof.get("bf16"):  # R2
        reasons.append(f"R2: bfloat16 on {profile_name} (no bf16 on compute capability {cc})")
    quant, why = quant_scheme_for(spec, prof)  # R3, R4
    if why:
        reasons.append(why)
    if spec.get("family") == "gemma" and dtype in ("float16", "float32"):  # R5
        reasons.append(f"R5: Gemma models do not run in {dtype} here (vLLM refuses float16 for Gemma 3; float32 "
                       "does not fit or breaks Triton shared memory on sm75)")

    gpu_util = float(env.get("ECGMETA_GPU_UTIL") or prof.get("gpu_memory_utilization")
                     or vd.get("gpu_memory_utilization", 0.9))
    max_model_len = int(vd.get("max_model_len", 8192))
    kv = kv_tokens(facts, prof, dtype, quant, max(tp, 1), gpu_util)  # R6
    kv_need = int(float((profiles.get("defaults") or {}).get("kv_min_factor", 1.0)) * max_model_len)
    if kv is None:
        notes.append("R6 unchecked: no memory facts in env/gpu_profiles.yaml model_specs")
    elif kv < kv_need:
        reasons.append(f"R6: KV cache ~{kv} tokens < {kv_need} needed (max_model_len {max_model_len}) on "
                       f"{profile_name} with tensor_parallel_size {tp}")

    if visible_gpus == -1:
        visible_gpus = visible_gpu_count(env)
    if visible_gpus is not None and tp > visible_gpus:  # R9
        reasons.append(f"R9: tensor_parallel_size {tp} > {visible_gpus} visible GPU(s)")
    heads = facts.get("num_attention_heads")
    if heads and tp > 0 and int(heads) % tp:
        reasons.append(f"R9: {heads} attention heads are not divisible by tensor_parallel_size {tp}")

    prof_env = {k: str(v) for k, v in (prof.get("env") or {}).items()}
    sampler = prof_env.get("VLLM_USE_FLASHINFER_SAMPLER", env.get("VLLM_USE_FLASHINFER_SAMPLER"))
    if sampler == "1" and cc < 8.0:  # R10
        reasons.append("R10: VLLM_USE_FLASHINFER_SAMPLER=1 on compute capability < 8.0")

    pinned = [str(v) for v in (spec.get("vllm_versions") or [pol.get("vllm_version")]) if v]  # R11
    fallback = pol.get("vllm_fallback")
    if fallback and env.get("ECGMETA_VLLM_FALLBACK") == str(fallback):
        pinned.append(str(fallback))
    ver = vllm_version or installed_vllm()
    if ver is None:
        reasons.append(f"R11: vLLM is not installed (pinned: {pinned})")
        ver = pinned[0] if pinned else "unknown"
    elif ver not in pinned:
        reasons.append(f"R11: vLLM {ver} is not the pinned version {pinned} (configs/models.yaml runtime)")

    overrides = {k: env[k] for k in ("ECGMETA_GPU_UTIL", "ECGMETA_MAX_NUM_SEQS", "ECGMETA_ENFORCE_EAGER",
                                     "ECGMETA_ALLOW_DEVIATION", "ECGMETA_E5_GPU_FAMILY", "ECGMETA_VLLM_FALLBACK",
                                     "ECGMETA_CONCURRENCY") if env.get(k)}
    return {
        "section": section, "key": key, "profile": profile_name, "purpose": purpose,
        "hf_id": spec.get("hf_id"), "revision": spec.get("revision"), "family": spec.get("family"),
        "dtype": dtype, "quant_scheme": quant, "vllm": ver, "gpu_family": family,
        "numerics": numerics_class(dtype, quant, ver, family),
        "tensor_parallel_size": tp, "max_model_len": max_model_len, "gpu_memory_utilization": gpu_util,
        "max_num_seqs": int(env.get("ECGMETA_MAX_NUM_SEQS") or prof["max_num_seqs"]),
        "attention_backend": prof.get("attention_backend"), "tokenizer_mode": spec.get("tokenizer_mode"),
        "extra_args": list(spec.get("extra_args") or []), "env": prof_env,
        "kv_cache_tokens_est": kv, "deviation": dev["id"] if dev else None, "overrides": overrides,
        "refusals": reasons, "notes": notes,
    }


def expected_runtime(section: str, key: str, profile_name: str, **kw) -> dict[str, Any]:
    """`plan` without enforcing: the numerics class a run on that profile must have."""
    return plan(section, key, profile_name, **kw)


def check_serve(section: str, key: str, profile_name: str, **kw) -> dict[str, Any]:
    """`plan`, raising RefusedCombo when any rule R1-R11 refuses the combination."""
    p = plan(section, key, profile_name, **kw)
    if p["refusals"]:
        raise RefusedCombo([f"{section}.{key} on {profile_name}: {r}" for r in p["refusals"]])
    return p


# ---------------------------------------------------------------- names
def new_server_id() -> str:
    return f"srv-{now_tag()}-{secrets.token_hex(2)}"


def new_session_id(platform: str | None = None) -> str:
    return f"{platform or detect_platform()}-{now_tag()}-{secrets.token_hex(2)}"


def served_name(hf_id: str, revision: str | None, numerics: str, server_id: str) -> str:
    """'<hf_id>@<rev8>+<numerics with _>+<server_id>': the model id the server answers to. Without its last
    '+<server_id>' part it is the cache namespace (`ns_of`)."""
    return f"{hf_id}@{str(revision or 'norev')[:8]}+{numerics.replace('/', '_')}+{server_id}"


def ns_of(served: str) -> str:
    return served.rsplit("+", 1)[0] if served.count("+") >= 2 else served


def server_id_of(served: str) -> str | None:
    return served.rsplit("+", 1)[1] if served.count("+") >= 2 else None


# ---------------------------------------------------------------- serve command
def _dedup_extra(extra: list[str], taken: set[str]) -> list[str]:
    """extra_args without flags already set (e.g. '--quantization fp8' is kept once)."""
    out, i = [], 0
    while i < len(extra):
        a = str(extra[i])
        has_val = i + 1 < len(extra) and not str(extra[i + 1]).startswith("--")
        if a.split("=", 1)[0] in taken:
            i += 2 if has_val and "=" not in a else 1
            continue
        out.append(a)
        if has_val and "=" not in a:
            out.append(str(extra[i + 1]))
            i += 1
        i += 1
    return out


def serve_args(p: dict[str, Any], server_id: str, port: int | None = None, mcfg: dict | None = None) -> list[str]:
    """argv after `vllm serve` for plan `p`: model first, every numerics-relevant flag explicit (never 'auto')."""
    vd = (mcfg or models()).get("vllm_defaults") or {}
    args = [str(p["hf_id"])]
    if p.get("revision"):
        args += ["--revision", str(p["revision"]), "--tokenizer-revision", str(p["revision"])]
    args += ["--served-model-name", served_name(p["hf_id"], p.get("revision"), p["numerics"], server_id),
             "--dtype", p["dtype"], "--tensor-parallel-size", str(p["tensor_parallel_size"]),
             "--max-model-len", str(p["max_model_len"]), "--gpu-memory-utilization", str(p["gpu_memory_utilization"]),
             "--max-num-seqs", str(p["max_num_seqs"]), "--seed", str(vd.get("seed", 0)),
             "--port", str(port or vd.get("port", 8000))]
    if vd.get("enable_prefix_caching", True):
        args.append("--enable-prefix-caching")
    if p.get("attention_backend"):
        args += ["--attention-backend", str(p["attention_backend"])]
    if p.get("tokenizer_mode"):
        args += ["--tokenizer-mode", str(p["tokenizer_mode"])]
    if os.environ.get("ECGMETA_ENFORCE_EAGER") == "1":
        args.append("--enforce-eager")
    taken = {a for a in args if a.startswith("--")}
    extra = _dedup_extra(p.get("extra_args") or [], taken)
    q = str(model_spec(p["section"], p["key"], mcfg).get("quantization") or "none")
    # awq/gptq: vLLM reads the method from the checkpoint and picks the Marlin kernel (0.32.0 log for
    # Qwen3-14B-AWQ: quantization=auto_awq, MarlinLinearKernel). An explicit '--quantization awq' may force the
    # older non-Marlin AWQ kernel, i.e. not the "awq-marlin" class this plan records.
    if q not in ("none", "gptq", "awq") and "--quantization" not in {a.split("=", 1)[0] for a in extra}:
        extra += ["--quantization", q]
    return args + extra


def serve_env_lines(p_or_profile: dict[str, Any]) -> list[str]:
    env = p_or_profile.get("env") or {}
    return [f"export {k}={shlex.quote(str(v))}" for k, v in sorted(env.items())]


# ---------------------------------------------------------------- GPU detection
def detect_gpus(runner: Callable[..., Any] = subprocess.run) -> list[dict[str, Any]] | None:
    """[{name, memory_mib, compute_cap, driver}] from nvidia-smi, or None when there is no NVIDIA GPU."""
    try:
        out = runner(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,driver_version",
                      "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    if getattr(out, "returncode", 1) != 0:
        return None
    gpus = []
    for line in out.stdout.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 3 and parts[0]:
            gpus.append({"name": parts[0], "memory_mib": float(parts[1] or 0), "compute_cap": float(parts[2] or 0),
                         "driver": parts[3] if len(parts) > 3 else ""})
    return gpus or None


def gpu_matches_profile(gpu_name: str | None, gpu_count: int | None, prof: dict[str, Any]) -> bool:
    """The GPU name matches the profile's anchored regex and the GPU count (nvidia-smi, all GPUs) is its count."""
    return bool(gpu_name) and re.search(prof["gpu_name_regex"], str(gpu_name)) is not None \
        and int(gpu_count or 0) == int(prof["gpu_count"])


def detect_profile(gpus: list[dict] | None = None, platform: str | None = None,
                   env: Mapping[str, str] | None = None, profiles: dict | None = None) -> str:
    """Profile matching this machine (platform, GPU name, GPU count). ECGMETA_PROFILE may only pick a profile that
    matches the detected GPU."""
    env = os.environ if env is None else env
    gpus = detect_gpus() if gpus is None else gpus
    if not gpus:
        raise RefusedCombo(["no NVIDIA GPU detected (nvidia-smi)"])
    platform = platform or detect_platform()
    profs = (profiles or load_profiles()).get("profiles") or {}
    names = {g["name"] for g in gpus}
    if len(names) > 1:
        raise RefusedCombo([f"mixed GPU models {sorted(names)}"])
    name = gpus[0]["name"]
    match = [k for k, v in profs.items() if re.search(v["gpu_name_regex"], name)
             and int(v["gpu_count"]) == len(gpus) and v["platform"] in (platform, "any")]
    want = env.get("ECGMETA_PROFILE")
    if want:
        if want not in match:
            raise RefusedCombo([f"ECGMETA_PROFILE={want} does not match this machine ({len(gpus)} x {name} on "
                                f"{platform}); matching: {match}"])
        return want
    if len(match) != 1:
        raise RefusedCombo([f"{len(match)} profiles match {len(gpus)} x {name} on {platform}: {match}"])
    return match[0]


# ---------------------------------------------------------------- manifests
def servers_dir() -> Path:
    return PATHS.outputs_dir / "servers"


def sessions_dir() -> Path:
    return PATHS.outputs_dir / "sessions"


def _write_json_new(path: Path, obj: dict) -> None:
    """Write a manifest once (never overwrite), refusing anything that looks like a token."""
    text = json.dumps(obj, indent=1, ensure_ascii=False, default=str)
    if contains_secret(text):
        raise RuntimeError(f"refusing to write {path.name}: it contains a Hugging Face token")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"{path} already exists (manifests are never overwritten)")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _utc() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def git_tags_at_head() -> list[str]:
    try:
        out = subprocess.run(["git", "tag", "--points-at", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True,
                             timeout=10)
        return [t for t in out.stdout.split() if t]
    except Exception:
        return []


def write_server_manifest(p: dict[str, Any], server_id: str, port: int, log_path: str, command: list[str],
                          gpus: list[dict] | None = None) -> Path:
    """outputs/servers/<server_id>.json: the plan, the exact serve command and the environment it ran in."""
    gpus = detect_gpus() if gpus is None else gpus
    commit = git_commit()
    man = {
        "server_id": server_id, "session_id": session_id(), "platform": detect_platform(),
        "profile": p["profile"], "purpose": p.get("purpose", "run"),
        "gpu_name": gpus[0]["name"] if gpus else None, "gpu_count": len(gpus or []),
        "driver": gpus[0].get("driver") if gpus else None, "versions": installed_versions(),
        "section": p["section"], "key": p["key"], "hf_id": p["hf_id"], "revision": p["revision"],
        "dtype": p["dtype"], "quant_scheme": p["quant_scheme"], "vllm": p["vllm"], "gpu_family": p["gpu_family"],
        "numerics": p["numerics"], "tensor_parallel_size": p["tensor_parallel_size"],
        "max_model_len": p["max_model_len"], "gpu_memory_utilization": p["gpu_memory_utilization"],
        "max_num_seqs": p["max_num_seqs"], "attention_backend": p.get("attention_backend"),
        "deviation": p.get("deviation"), "overrides": p.get("overrides") or {},
        "served_name": served_name(p["hf_id"], p.get("revision"), p["numerics"], server_id),
        "port": port, "command": [scrub(c) for c in command], "commit": commit.replace("-dirty", ""),
        "dirty": commit.endswith("-dirty"), "tags": git_tags_at_head(), "started_utc": _utc(),
        "log_path": log_path, "env": safe_env(), "kv_cache_tokens_est": p.get("kv_cache_tokens_est"),
    }
    path = servers_dir() / f"{server_id}.json"
    _write_json_new(path, man)
    return path


_LOG_PATTERNS = {
    "dtype": re.compile(r"dtype=torch\.(\w+)"),
    "quantization": re.compile(r"quantization=(\w+)"),
    "attention_backend": re.compile(r"Using (\w+) (?:attention )?backend"),
    "kv_cache_tokens": re.compile(r"GPU KV cache size: ([\d,]+) tokens"),
}
_KERNEL = re.compile(r"Using (\w+) for (\w+)")


def parse_server_log(text: str) -> dict[str, Any]:
    """What the vLLM log says the server resolved (None when a line is absent)."""
    out: dict[str, Any] = {}
    for k, rx in _LOG_PATTERNS.items():
        m = rx.findall(text or "")
        # dtype / quantization: the first match is the engine config line; a later 'dtype=torch.float32' (e.g.
        # logits or a sampler message) must not be read as the model dtype. KV cache, backend: the last report.
        out[k] = (m[0] if k in ("dtype", "quantization") else m[-1]) if m else None
    if out["kv_cache_tokens"] is not None:
        out["kv_cache_tokens"] = int(out["kv_cache_tokens"].replace(",", ""))
    if out["quantization"] == "None":
        out["quantization"] = None
    out["kernels"] = sorted({f"{a} for {b}" for a, b in _KERNEL.findall(text or "") if "Kernel" in a or "Method" in b})
    return out


def compare_resolved(man: dict[str, Any], resolved: dict[str, Any], server_version: str | None) -> list[str]:
    """Contradictions between the plan in the manifest and what the server resolved (missing lines are not
    contradictions)."""
    bad = []
    if resolved.get("dtype") and resolved["dtype"] != man["dtype"]:
        bad.append(f"dtype resolved {resolved['dtype']} != planned {man['dtype']}")
    q = resolved.get("quantization")
    base = man["quant_scheme"].split("-", 1)[0]
    want = {"none": None, "bnb4": "bitsandbytes"}.get(base, base)
    if "quantization" in resolved and resolved.get("dtype") is not None:
        if want is None and q is not None:
            bad.append(f"quantization resolved {q} but none planned")
        elif want is not None and (q is None or want not in q):
            bad.append(f"quantization resolved {q} != planned {man['quant_scheme']}")
    if server_version and server_version != man["vllm"]:
        bad.append(f"server reports vLLM {server_version} != planned {man['vllm']}")
    return bad


def _get_json(url: str, timeout: float = 10.0) -> Any:
    import urllib.request

    with urllib.request.urlopen(url, timeout=timeout) as r:  # noqa: S310 (local vLLM server)
        return json.loads(r.read().decode("utf-8"))


def load_server_manifest(server_id: str, directory: Path | None = None) -> dict[str, Any] | None:
    """Preliminary manifest merged with <id>.final.json when it exists (`finalized` says which)."""
    d = directory or servers_dir()
    prelim, final = d / f"{server_id}.json", d / f"{server_id}.final.json"
    if not prelim.exists():
        return None
    man = json.loads(prelim.read_text(encoding="utf-8"))
    if final.exists():
        man.update(json.loads(final.read_text(encoding="utf-8")))
    man["finalized"] = final.exists()
    return man


def server_manifest(base_url: str, fetch: Callable[[str], Any] = _get_json,
                    directory: Path | None = None) -> dict[str, Any] | None:
    """Manifest of the server at base_url (…/v1): its /models id carries the server id. None when the server was
    not started by scripts/serve_vllm.sh or its manifest is not on this machine."""
    data = fetch(base_url.rstrip("/") + "/models")
    ids = [m.get("id") for m in (data or {}).get("data", []) if isinstance(m, dict)]
    ours = [i for i in ids if i and server_id_of(i)]
    if len(ours) != 1:
        return None
    man = load_server_manifest(server_id_of(ours[0]), directory)
    if man is not None and man.get("served_name") != ours[0]:
        raise RuntimeError(f"server at {base_url} answers as {ours[0]} but its manifest says {man.get('served_name')}")
    return man


def finalize_manifest(server_id: str, port: int, wait_s: float = 0.0, fetch: Callable[[str], Any] = _get_json,
                      directory: Path | None = None) -> tuple[Path, list[str]]:
    """Wait until the server lists its served name, then write <id>.final.json with what it resolved. Returns the
    path and the contradictions with the plan (empty = consistent)."""
    d = directory or servers_dir()
    man = load_server_manifest(server_id, d)
    if man is None:
        raise FileNotFoundError(f"no manifest for {server_id} in {d}")
    base = f"http://localhost:{port}"
    deadline = time.time() + wait_s
    while True:
        try:
            ids = [m.get("id") for m in fetch(base + "/v1/models").get("data", [])]
            if man["served_name"] in ids:
                break
        except Exception:
            pass
        if time.time() >= deadline:
            raise TimeoutError(f"server {server_id} did not list {man['served_name']} within {wait_s:.0f} s")
        time.sleep(5)
    try:
        server_version = (fetch(base + "/version") or {}).get("version")
    except Exception:
        server_version = None
    log = Path(man.get("log_path") or "")
    log = log if log.is_absolute() else REPO_ROOT / log
    text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
    resolved = parse_server_log(text)
    bad = compare_resolved(man, resolved, server_version)
    final = {"resolved": resolved, "vllm_server_version": server_version, "ready_utc": _utc(),
             "consistent": not bad, "contradictions": bad}
    if resolved.get("kv_cache_tokens") is not None:
        final["kv_cache_tokens"] = resolved["kv_cache_tokens"]
    path = d / f"{server_id}.final.json"
    _write_json_new(path, final)
    return path, bad


def runtime_block(man: dict[str, Any]) -> dict[str, Any]:
    """The part of a server manifest that enters a metric's config hash."""
    return {k: man.get(k) for k in ("numerics", "dtype", "quant_scheme", "vllm", "gpu_family")}


def verify_manifest(man: dict[str, Any], section: str, key: str, mcfg: dict | None = None,
                    profiles: dict | None = None, rules_text: str | None = None) -> dict[str, Any]:
    """Check a live server's manifest against the policy: right model and revision, finalized and consistent, and a
    numerics class equal to what configs/models.yaml gives on its profile. Returns `runtime_block`."""
    spec = model_spec(section, key, mcfg)
    bad = []
    if (man.get("section"), man.get("key")) != (section, key):
        bad.append(f"server serves {man.get('section')}.{man.get('key')}, not {section}.{key}")
    if man.get("hf_id") != spec.get("hf_id") or str(man.get("revision")) != str(spec.get("revision")):
        bad.append(f"server model {man.get('hf_id')}@{man.get('revision')} != models.yaml "
                   f"{spec.get('hf_id')}@{spec.get('revision')}")
    if not man.get("finalized"):
        bad.append(f"server {man.get('server_id')} manifest is not finalized (finalize-manifest did not run)")
    elif not man.get("consistent", False):
        bad.append(f"server {man.get('server_id')} resolved settings contradict the plan: {man.get('contradictions')}")
    if man.get("purpose") == "bench":
        bad.append("a bench server (purpose=bench) may not score metrics")
    # the GPU family in the numerics class comes from the profile name: the GPU the server really ran on must be
    # the profile's (an ECGMETA_PROFILE set by hand on another machine would mislabel the class)
    try:
        prof = get_profile(str(man.get("profile")), profiles)
        if not gpu_matches_profile(man.get("gpu_name"), man.get("gpu_count"), prof):
            bad.append(f"server ran on {man.get('gpu_count')} x {man.get('gpu_name')}, not on profile "
                       f"{man.get('profile')} ({prof['gpu_count']} x /{prof['gpu_name_regex']}/)")
    except RefusedCombo as e:
        bad.extend(e.reasons)
    if not bad:
        env = {**(man.get("env") or {})}
        exp = plan(section, key, man["profile"], vllm_version=man.get("vllm"), env=env, mcfg=mcfg, profiles=profiles,
                   rules_text=rules_text, visible_gpus=None)
        if exp["numerics"] != man.get("numerics"):
            bad.append(f"server numerics {man.get('numerics')} != expected {exp['numerics']} on {man['profile']}")
        bad += [f"policy: {r}" for r in exp["refusals"]]
    if bad:
        raise RefusedCombo(bad)
    return runtime_block(man)


# ---------------------------------------------------------------- sessions, deadline, prefetch
def write_session_start(stage: str = "", sid: str | None = None) -> tuple[str, Path]:
    sid = sid or new_session_id()
    gpus = detect_gpus()
    commit = git_commit()
    man = {"session_id": sid, "stage": stage, "platform": detect_platform(),
           "profile": os.environ.get("ECGMETA_PROFILE"), "gpus": gpus, "python": sys.version.split()[0],
           "versions": installed_versions(), "commit": commit.replace("-dirty", ""), "dirty": commit.endswith("-dirty"),
           "tags": git_tags_at_head(), "started_utc": _utc(), "env": safe_env()}
    path = sessions_dir() / f"{sid}.json"
    _write_json_new(path, man)
    return sid, path


def write_session_end(sid: str, status: int) -> Path:
    start = sessions_dir() / f"{sid}.json"
    hours = None
    if start.exists():
        t0 = json.loads(start.read_text(encoding="utf-8")).get("started_utc")
        if t0:
            t0d = dt.datetime.fromisoformat(t0.replace("Z", "+00:00"))
            hours = round((dt.datetime.now(dt.timezone.utc) - t0d).total_seconds() / 3600, 3)
    path = sessions_dir() / f"{sid}.end.json"
    _write_json_new(path, {"session_id": sid, "ended_utc": _utc(), "exit_status": status, "hours": hours})
    return path


def deadline_ok(env: Mapping[str, str] | None = None, now: dt.datetime | None = None) -> bool:
    """False once ECGMETA_DEADLINE_UTC (ISO time) has passed; True when unset."""
    env = os.environ if env is None else env
    v = env.get("ECGMETA_DEADLINE_UTC")
    if not v:
        return True
    t = dt.datetime.fromisoformat(v.replace("Z", "+00:00"))
    if t.tzinfo is None:
        t = t.replace(tzinfo=dt.timezone.utc)
    return (now or dt.datetime.now(dt.timezone.utc)) < t


def prefetch_files(names: list[str]) -> list[str]:
    """Files to download before an offline server start: hf_pin.select_files (weights + config, tokenizer, chat
    template), without Mistral's duplicate consolidated.safetensors next to HF shards, plus top-level *.py
    referenced by auto_map (GREEN's tokenizer code)."""
    from .hf_pin import select_files

    top = [n for n in names if "/" not in n]
    files = select_files(names)
    if any(re.fullmatch(r"model-\d+-of-\d+\.safetensors", n) for n in top):
        files = [f for f in files if not f.startswith("consolidated")]
    files += [n for n in top if n.endswith(".py")]
    return sorted(set(files))


def prefetch(section: str, key: str) -> str:
    """Download the pinned snapshot of section.key into the HF cache (token read from the environment by
    huggingface_hub, never printed)."""
    from huggingface_hub import HfApi, snapshot_download

    spec = model_spec(section, key)
    rev = spec.get("revision")
    names = [s.rfilename for s in HfApi().model_info(spec["hf_id"], revision=rev, files_metadata=False).siblings or []]
    return snapshot_download(repo_id=spec["hf_id"], revision=rev, allow_patterns=prefetch_files(names))


# ---------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ecgmeta.runtime")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("detect")
    sub.add_parser("new-server-id")
    sub.add_parser("default-port")
    s = sub.add_parser("session-start")
    s.add_argument("--stage", default="")
    s = sub.add_parser("session-end")
    s.add_argument("--session", default=None)
    s.add_argument("--status", type=int, default=0)
    for name in ("check", "expect", "serve-args", "prefetch", "write-manifest"):
        s = sub.add_parser(name)
        s.add_argument("--section", required=True)
        s.add_argument("--key", required=True)
        if name != "prefetch":
            s.add_argument("--profile", default=None)
            s.add_argument("--purpose", choices=["run", "bench"], default="run")
            s.add_argument("--vllm", default=None)
        if name in ("serve-args", "write-manifest"):
            s.add_argument("--server-id", required=True)
            s.add_argument("--port", type=int, default=None)
        if name == "write-manifest":
            s.add_argument("--log", required=True)
            s.add_argument("command", nargs=argparse.REMAINDER)
    s = sub.add_parser("serve-env")
    s.add_argument("--profile", default=None)
    s = sub.add_parser("finalize-manifest")
    s.add_argument("--server-id", required=True)
    s.add_argument("--port", type=int, required=True)
    s.add_argument("--wait", type=float, default=0.0)
    s.add_argument("--kill-pid", type=int, default=None)
    a = ap.parse_args(argv)

    def prof(on_this_machine: bool = False) -> str:
        """The profile to plan for. on_this_machine (serve-args, write-manifest): it must match the GPUs that
        nvidia-smi reports here, since its family becomes part of the numerics class."""
        name = a.profile or os.environ.get("ECGMETA_PROFILE")
        if on_this_machine:
            return detect_profile(env={"ECGMETA_PROFILE": name} if name else {})
        return name or detect_profile()

    try:
        if a.cmd == "detect":
            print(detect_profile())
        elif a.cmd == "new-server-id":
            print(new_server_id())
        elif a.cmd == "default-port":
            print((models().get("vllm_defaults") or {}).get("port", 8000))
        elif a.cmd == "session-start":
            sid, _ = write_session_start(a.stage, os.environ.get("ECGMETA_SESSION") or None)
            print(sid)
        elif a.cmd == "session-end":
            print(write_session_end(a.session or session_id(), a.status))
        elif a.cmd == "check":
            p = check_serve(a.section, a.key, prof(), purpose=a.purpose, vllm_version=a.vllm)
            print(f"OK {a.section}.{a.key} on {p['profile']}: {p['numerics']} tp={p['tensor_parallel_size']}")
        elif a.cmd == "expect":
            p = plan(a.section, a.key, prof(), purpose=a.purpose, vllm_version=a.vllm, visible_gpus=None)
            print(json.dumps(p, indent=1, ensure_ascii=False))
        elif a.cmd == "serve-args":
            p = check_serve(a.section, a.key, prof(on_this_machine=True), purpose=a.purpose, vllm_version=a.vllm)
            print("\n".join(serve_args(p, a.server_id, a.port)))
        elif a.cmd == "serve-env":
            print("\n".join(serve_env_lines(get_profile(prof()))))
        elif a.cmd == "prefetch":
            print(prefetch(a.section, a.key))
        elif a.cmd == "write-manifest":
            p = check_serve(a.section, a.key, prof(on_this_machine=True), purpose=a.purpose, vllm_version=a.vllm)
            cmd = [c for c in a.command if c != "--"]
            port = a.port or (models().get("vllm_defaults") or {}).get("port", 8000)
            print(write_server_manifest(p, a.server_id, port, a.log, cmd))
        elif a.cmd == "finalize-manifest":
            path, bad = finalize_manifest(a.server_id, a.port, a.wait)
            print(f"[finalize] {path}")
            if bad:
                print("[finalize] server contradicts its plan:\n  - " + "\n  - ".join(bad), file=sys.stderr)
                if a.kill_pid:
                    import signal

                    os.kill(a.kill_pid, signal.SIGTERM)
                return EXIT_MISMATCH
    except RefusedCombo as e:
        print(str(e), file=sys.stderr)
        return EXIT_REFUSED
    return 0


if __name__ == "__main__":
    sys.exit(main())
