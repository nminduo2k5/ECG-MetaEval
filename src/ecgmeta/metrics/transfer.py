"""Metrics transferred from chest X-ray report evaluation (mục 6.1 #13-15).

GREEN     : public GREEN model (StanfordAIMI). Wrapper around the official `green_score` package.
RaTEScore : authors' public code (`RaTEScore` package).
CRIMSON   : authors' code, crimson-score 0.2.2 copied byte for byte into third_party/crimson_score_0_2_2
            (MIT; provenance in its NGUON.md), with their fine-tuned judge rajpurkarlab/medgemma-4b-it-crimson
            run in-process by vLLM like the package's api="vllm" path. Only dtype may differ: the package fixes
            bfloat16, which needs compute capability >= 8.0 (Colab/Kaggle T4 has 7.5); on T4 the only working
            setup is float32 on two GPUs. Library versions follow the package's pins. RULES.md decision 22.
The GREEN and RaTEScore APIs below follow the authors' READMEs; check them against the installed version
(TODO 05/12) and record the version in outputs/runs.csv.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from ..config import PATHS, REPO_ROOT, models
from .base import Metric, ScoreResult, register


@register("green")
class GREENMetric(Metric):
    name, family = "green", "transfer"
    uses_llm = True

    def __init__(self, batch_size: int = 16) -> None:
        self.model_name = models()["transfer_metrics"]["green"]["hf_id"]
        self.batch_size = batch_size
        self._m = None

    def config(self):
        return {"hf_id": self.model_name, "revision": models()["transfer_metrics"]["green"].get("revision"),
                "package": "green_score"}

    def score_batch(self, candidates, references):
        if self._m is None:
            from green_score import GREEN  # type: ignore

            from ..hf_pin import local_snapshot

            out_dir = PATHS.raw_dir / "green" / "_pkg"
            out_dir.mkdir(parents=True, exist_ok=True)
            # GREEN loads with from_pretrained(model_name): a local snapshot of the pinned commit works the same
            rev = models()["transfer_metrics"]["green"].get("revision")
            self._m = GREEN(local_snapshot(self.model_name, rev), output_dir=str(out_dir))
        res = self._m(list(references), list(candidates))
        # README: mean, std, green_score_list, summary, result_df = green_scorer(refs, hyps)
        scores = res[2]
        df = res[4] if len(res) > 4 else None
        raws = df.to_dict(orient="records") if df is not None else [None] * len(scores)
        return [ScoreResult(float(s) if s is not None else None, {"green_analysis": r}) for s, r in zip(scores, raws)]


@register("ratescore")
class RaTEScoreMetric(Metric):
    name, family = "ratescore", "transfer"

    def __init__(self) -> None:
        self._m = None

    def config(self):
        try:
            import importlib.metadata as md

            ver = md.version("RaTEScore")
        except Exception:
            ver = "unknown"
        return {"package": "RaTEScore", "version": ver}

    def score_batch(self, candidates, references):
        if self._m is None:
            from RaTEScore import RaTEScore  # type: ignore

            self._m = RaTEScore()
        scores = self._m.compute_score(list(candidates), list(references))
        return [ScoreResult(float(s)) for s in scores]


# ---------------------------------------------------------------- CRIMSON (authors' code, vendored)
CRIMSON_DIR = REPO_ROOT / "third_party" / "crimson_score_0_2_2"
CRIMSON_SHA256 = {  # crimson-score 0.2.2 wheel = github.com/rajpurkarlab/CRIMSON @07e3331 (NGUON.md)
    "CRIMSON/__init__.py": "e6df5ba77ee0930514ab8872a3d068fa5b9d3f52ab1c054c92df2ca8e88ff1e6",
    "CRIMSON/generate_score.py": "d101fb333c16668ec7cd0e915c95d48ca363a12073cfcc1ee3e07dffb96aa361",
    "CRIMSON/prompt_parts.py": "e97fe82d4fbb097c1c37bf0d7e96c0551f80b30e5ebf5cf5107c0502527c5a3e",
    "CRIMSON/utils.py": "3a3df1fb074977283cb381f44d3c21ab1b4e77754e93cf1c93459733533c3664",
    "LICENSE": "b452646775796b57b1f5e507311a2282fe9132394d9ac44fb70306c090b0dff4",
}
# What CRIMSONScore.__init__(api="vllm") passes (generate_score.py lines 71-79). __init__ itself is skipped: it
# hard-codes dtype and downloads an unpinned snapshot. tests/test_rubrics_original.py checks these against the code.
CRIMSON_UPSTREAM_DTYPE = "bfloat16"
CRIMSON_MAX_MODEL_LEN = 8192
CRIMSON_TEMPERATURE = 0.0
# The package's own pins (pyproject.toml @07e3331: transformers>=5.3.0, vllm>=0.18.0). The model's config.json, written
# by transformers 5.3.0, stores RoPE only as nested `rope_parameters` (global layers: linear x8). transformers 4.x
# ignores that key: vLLM <= 0.11.2 then runs the global layers without the x8 scaling (no error, different scores),
# and later vLLM releases refuse to load. requirements-crimson.txt installs a matching environment.
CRIMSON_MIN_VERSIONS = {"transformers": "5.3.0", "vllm": "0.18.0"}
# float32 needs ~14.5 GiB for the weights (3,880,263,168 parameters in the pinned safetensors x 4 bytes), plus the KV
# cache of one 8192-token sequence (~2.2 GiB: 34 layers x K,V x 4 heads x 256 x 4 bytes x 8192) and ~1 GiB of runtime.
CRIMSON_FP32_NEED_GIB = 14.5 + 2.2 + 1.0
VLLM_GPU_MEMORY_UTILIZATION = 0.9   # vLLM's default; LLM() is called without it, as in the package


def check_crimson_vendor() -> list[str]:
    """Vendored CRIMSON files whose sha256 differs from crimson-score 0.2.2 ([] = intact)."""
    bad = []
    for rel, want in CRIMSON_SHA256.items():
        p = CRIMSON_DIR / rel
        got = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "missing"
        if got != want:
            bad.append(f"third_party/crimson_score_0_2_2/{rel}: sha256 {got[:12]} != {want[:12]}")
    return bad


def crimson_class():
    """CRIMSONScore from the vendored copy, after the sha256 check. Refuses any other `CRIMSON` package
    (e.g. a pip-installed one imported earlier)."""
    bad = check_crimson_vendor()
    if bad:
        raise RuntimeError("vendored CRIMSON was modified:\n" + "\n".join(bad))
    pkg_dir = (CRIMSON_DIR / "CRIMSON").resolve()
    mod = sys.modules.get("CRIMSON")
    if mod is None:
        sys.path.insert(0, str(CRIMSON_DIR))
        try:
            import CRIMSON as mod  # type: ignore  # noqa: N811
        finally:
            sys.path.remove(str(CRIMSON_DIR))
    f = getattr(mod, "__file__", None)
    if not f or Path(f).resolve().parent != pkg_dir:
        raise RuntimeError(f"`CRIMSON` is {f}, not the vendored copy in {pkg_dir}")
    from CRIMSON.generate_score import CRIMSONScore  # type: ignore

    return CRIMSONScore


def vllm_dtype(dtype: str = "auto") -> str:
    """'auto' -> bfloat16 (the package's dtype) when the GPU has compute capability >= 8.0 (A100, L4, ...),
    else float32. Never float16: vLLM >= 0.10.2 refuses float16 for model_type gemma3_text ("numerical
    instability"), and older vLLM releases cannot read this model's RoPE settings (CRIMSON_MIN_VERSIONS).
    float32 does not fit one 16 GB T4: use two (--tp 2). Explicit values pass through; check_crimson_runtime
    rejects the ones that cannot work."""
    if dtype != "auto":
        return dtype
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CRIMSON needs a CUDA GPU (Colab/Kaggle)")
    return CRIMSON_UPSTREAM_DTYPE if torch.cuda.get_device_capability(0)[0] >= 8 else "float32"


def crimson_versions() -> dict[str, str | None]:
    """Installed versions of the libraries that decide how the model is loaded (None = not installed)."""
    from importlib.metadata import PackageNotFoundError, version

    out: dict[str, str | None] = {}
    for pkg in ("transformers", "vllm", "torch"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


def visible_gpus() -> list[tuple[str, float, tuple[int, int]]]:
    """(name, total memory in GiB, compute capability) of every visible CUDA device."""
    import torch

    return [(torch.cuda.get_device_name(i), torch.cuda.get_device_properties(i).total_memory / 2**30,
             tuple(torch.cuda.get_device_capability(i))) for i in range(torch.cuda.device_count())]


def check_crimson_runtime(dtype: str, tensor_parallel_size: int, versions: dict | None = None,
                          gpus: list | None = None) -> list[str]:
    """Why this setup cannot run the model the way the package does ([] = it can)."""
    from packaging.version import InvalidVersion, Version

    bad = []
    versions = crimson_versions() if versions is None else versions
    for pkg, need in CRIMSON_MIN_VERSIONS.items():
        have = versions.get(pkg)
        try:
            ok = have is not None and Version(have) >= Version(need)
        except InvalidVersion:
            ok = False
        if not ok:
            bad.append(f"{pkg} {have} < {need} (the package's pin): pip install -r requirements-crimson.txt")
    if dtype == "float16":
        bad.append("float16: vLLM >= 0.10.2 refuses float16 for model_type gemma3_text (numerical instability)")
    elif dtype not in ("bfloat16", "float32"):
        bad.append(f"dtype {dtype!r}: use bfloat16 (the package's) or float32")
    gpus = visible_gpus() if gpus is None else gpus
    use = gpus[:tensor_parallel_size]
    if len(use) < tensor_parallel_size:
        bad.append(f"--tp {tensor_parallel_size} needs {tensor_parallel_size} visible GPUs, found {len(gpus)}")
    elif dtype == "bfloat16" and any(cc[0] < 8 for _, _, cc in use):
        bad.append("bfloat16 needs compute capability >= 8.0 (L4, A100); T4 has 7.5: use --dtype float32 --tp 2")
    elif dtype == "float32":
        usable = tensor_parallel_size * VLLM_GPU_MEMORY_UTILIZATION * min(mem for _, mem, _ in use)
        if usable < CRIMSON_FP32_NEED_GIB:
            bad.append(f"float32 needs ~{CRIMSON_FP32_NEED_GIB:.1f} GiB; {tensor_parallel_size} x "
                       f"{VLLM_GPU_MEMORY_UTILIZATION} x {min(mem for _, mem, _ in use):.1f} GiB = {usable:.1f} GiB: "
                       "on T4 use two GPUs (--dtype float32 --tp 2), or a GPU with bfloat16 (L4, A100)")
    return bad


@register("crimson")
class CRIMSONMetric(Metric):
    """CRIMSON score (-1..1) of each candidate against its reference, with the authors' prompt, model,
    parser and formula. One deviation at most: dtype (config 'dtype' vs 'dtype_upstream')."""

    name, family = "crimson", "transfer"
    uses_llm = True
    in_process_vllm = True  # 11_run_metric passes --dtype / --tp

    def __init__(self, dtype: str | None = None, tensor_parallel_size: int | None = None) -> None:
        spec = models()["transfer_metrics"]["crimson"]
        self.hf_id, self.revision = spec["hf_id"], spec.get("revision")
        self.dtype = dtype or spec.get("dtype", "auto")
        self.tensor_parallel_size = int(tensor_parallel_size or spec.get("tensor_parallel_size", 1))
        self._dtype: str | None = None
        self._scorer = None
        self._gpu = ""

    @property
    def resolved_dtype(self) -> str:
        if self._dtype is None:
            self._dtype = vllm_dtype(self.dtype)
        return self._dtype

    def config(self):
        cls = crimson_class()
        return {"hf_id": self.hf_id, "revision": self.revision, "package": "crimson-score==0.2.2 (vendored)",
                "vendored_sha256": CRIMSON_SHA256, "api": "vllm", "model_name": cls.DEFAULT_HF_MODEL,
                "include_guidelines": False, "dtype": self.resolved_dtype, "dtype_upstream": CRIMSON_UPSTREAM_DTYPE,
                "tensor_parallel_size": self.tensor_parallel_size, "max_model_len": CRIMSON_MAX_MODEL_LEN,
                "temperature": CRIMSON_TEMPERATURE, "max_tokens": cls.DEFAULT_MAX_NEW_TOKENS,
                "versions": crimson_versions()}

    @property
    def scorer(self):
        if self._scorer is None:
            import torch
            from vllm import LLM, SamplingParams  # type: ignore

            from ..hf_pin import local_snapshot, vllm_ready_dir

            bad = check_crimson_runtime(self.resolved_dtype, self.tensor_parallel_size)
            if bad:  # before downloading ~8 GB of weights
                raise RuntimeError("CRIMSON cannot run as the package does here (RULES.md decision 22):\n  - "
                                   + "\n  - ".join(bad))
            cls = crimson_class()
            s = cls.__new__(cls)
            s.api = "vllm"
            # The package compares model_name with DEFAULT_HF_MODEL to leave the guidelines out of the prompt
            # (the model was fine-tuned without them): keep the name, load the pinned local snapshot.
            s.model_name = cls.DEFAULT_HF_MODEL
            assert self.hf_id == cls.DEFAULT_HF_MODEL, (self.hf_id, cls.DEFAULT_HF_MODEL)
            s.llm = LLM(model=vllm_ready_dir(local_snapshot(self.hf_id, self.revision)), dtype=self.resolved_dtype,
                        max_model_len=CRIMSON_MAX_MODEL_LEN, tensor_parallel_size=self.tensor_parallel_size)
            s.sampling_params = SamplingParams(temperature=CRIMSON_TEMPERATURE, max_tokens=cls.DEFAULT_MAX_NEW_TOKENS)
            self._gpu = torch.cuda.get_device_name(0)
            self._scorer = s
        return self._scorer

    def score_batch(self, candidates, references):
        """CRIMSONScore.evaluate_batch, step by step, so that the model's text is kept even when it does not
        parse (the package then returns None; so do we, with the error)."""
        s = self.scorer
        prompts = [s._build_evaluation_prompt(r, c) for c, r in zip(candidates, references)]
        responses = s._chat_completion_batch(prompts)
        meta = {"dtype": self.resolved_dtype, "gpu": self._gpu}
        out = []
        for i, text in enumerate(responses):
            raw = {"response": text}
            try:
                res = s._calculate_crimson(s._parse_json_response(text, batch_idx=i))
            except Exception as e:  # what evaluate_batch catches
                raw["error"] = f"{type(e).__name__}: {e}"
                out.append(ScoreResult(None, raw, dict(meta)))
                continue
            raw.update(res)  # raw_evaluation, error_counts, weighted_error_counts, metrics, crimson_score
            out.append(ScoreResult(float(res["crimson_score"]), raw, dict(meta)))
        return out
