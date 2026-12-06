"""Async client for an OpenAI-compatible vLLM server (mục 6.2).

* temperature 0 by default, many concurrent requests (vLLM batches them)
* every call is logged verbatim (prompt, output, tokens, latency, seed, model) - golden rule 3
* optional structured output: JSON schema (response_format or vLLM guided_json), or plain JSON mode
  (response_format {"type": "json_object"}) when an original metric used it
* resumable: callers pass a `key`; keys already present in the log directory are skipped
* provenance: a client made by `client_for` talks only to a server started by scripts/serve_vllm.sh. Its manifest
  (outputs/servers/<server_id>.json, src/ecgmeta/runtime.py) must name the same model and revision as
  configs/models.yaml. Every logged call carries `ns` (model@revision+numerics class) and `server_id`, and a call is
  reused only from rows of the same `ns`: outputs of a float16 server are never reused for a bfloat16 one.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tqdm import tqdm

from ..config import models
from ..io_utils import read_jsonl_dir, text_key, timestamped, write_jsonl


@dataclass
class Request:
    key: str
    messages: list[dict[str, str]]
    temperature: float = 0.0
    max_tokens: int = 768
    seed: int | None = 0
    json_schema: dict | None = None
    json_mode: bool = False  # response_format {"type": "json_object"} (ignored when json_schema is set)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def ckey(self) -> str:
        """Cache key = logical key + hash of everything sent to the model. A changed prompt, schema, JSON mode,
        temperature, seed or token cap is therefore a NEW call (tuning never reuses stale outputs)."""
        sent: list[Any] = [self.messages, self.temperature, self.max_tokens, self.seed, self.json_schema]
        if self.json_mode:  # appended only when set: keys of every other request stay as before
            sent.append("json_object")
        payload = json.dumps(sent, sort_keys=True, ensure_ascii=False)
        return f"{self.key}#{text_key(payload)[:12]}"


def with_reminder(messages: list[dict[str, str]], reminder: str) -> list[dict[str, str]]:
    """Retry prompt: the reminder is appended to the last user turn instead of being sent as a new turn. Some chat
    templates (Gemma 3, i.e. MedGemma) reject two user turns in a row ("Conversation roles must alternate"), so a new
    turn would make every retry fail on those backbones only."""
    out = [dict(m) for m in messages]
    if not out or out[-1].get("role") != "user":
        raise ValueError("retry prompt: the last message must be a user turn")
    out[-1]["content"] = f"{out[-1]['content']}\n\n{reminder}"
    return out


@dataclass
class Response:
    key: str
    text: str | None
    ok: bool
    error: str | None
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    finish_reason: str | None
    meta: dict[str, Any]


class _LogIndex:
    """ckey -> (file, byte offset) of the latest OK row of one cache namespace in a log directory. Files are only
    ever appended to, so each refresh reads just the new bytes: no quadratic re-reading of a growing log, and only
    offsets (not outputs) are held in memory."""

    def __init__(self, directory: Path, ns: str | None) -> None:
        self.dir, self.ns = Path(directory), ns
        self.pos: dict[str, int] = {}
        self.where: dict[str, tuple[Path, int]] = {}

    def refresh(self) -> "_LogIndex":
        if not self.dir.exists():
            return self
        for p in sorted(self.dir.glob("*.jsonl")):
            start, size = self.pos.get(p.name, 0), p.stat().st_size
            if size < start:  # replaced file: read it again
                start = 0
                self.where = {k: v for k, v in self.where.items() if v[0] != p}
            if size == start:
                continue
            off = start
            with open(p, "rb") as fh:
                fh.seek(start)
                for line in fh:
                    if not line.endswith(b"\n"):  # line still being written: read it next time
                        break
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        r = None  # truncated line from an interrupted run
                    if isinstance(r, dict) and r.get("ok") and r.get("ckey") and r.get("ns") == self.ns:
                        self.where[r["ckey"]] = (p, off)
                    off += len(line)
            self.pos[p.name] = off
        return self

    def get(self, ckey: str) -> dict | None:
        loc = self.where.get(ckey)
        if loc is None:
            return None
        with open(loc[0], "rb") as fh:
            fh.seek(loc[1])
            return json.loads(fh.readline())


class LLMClient:
    # Class-level defaults: test doubles that skip __init__ (FakeLLM, LLMClient.__new__) still have them.
    ns: str | None = None          # cache namespace: served model name without the server id (runtime.ns_of)
    server_id: str | None = None
    manifest: dict | None = None   # server manifest (runtime.server_manifest) when the client was made by client_for
    expect: dict | None = None     # {"section", "key"} the server must serve

    def __init__(self, base_url: str = "http://localhost:8000/v1", model: str | None = None,
                 concurrency: int | None = None, timeout: float | None = None, max_retries: int = 3,
                 structured_output: str | None = None, api_key: str = "EMPTY",
                 extra_body: dict | None = None, manifest: dict | None = None, expect: dict | None = None) -> None:
        from openai import AsyncOpenAI  # optional dependency

        d = models()["vllm_defaults"]
        self.base_url = base_url
        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=timeout or d["request_timeout_s"])
        self.model = model
        # ECGMETA_CONCURRENCY: operational override after the freeze (the value used is logged in runs.csv)
        self.concurrency = concurrency or int(os.environ.get("ECGMETA_CONCURRENCY") or d["concurrency"])
        self.max_retries = max_retries
        self.structured_output = structured_output or d.get("structured_output", "response_format")
        # e.g. {"chat_template_kwargs": {"enable_thinking": False}} for Qwen3 (configs/models.yaml)
        self.extra_body = dict(extra_body or {})
        self.expect = expect
        if manifest is not None:
            from ..runtime import ns_of

            self.manifest = manifest
            self.model = manifest["served_name"]
            self.ns = ns_of(manifest["served_name"])
            self.server_id = manifest.get("server_id")

    def log_index(self, log_dir: Path) -> _LogIndex:
        """Index of this client's namespace in log_dir, kept per client and refreshed incrementally."""
        idx = self.__dict__.setdefault("_log_indexes", {})
        k = (str(Path(log_dir).resolve()), self.ns)
        if k not in idx:
            idx[k] = _LogIndex(Path(log_dir), self.ns)
        return idx[k].refresh()

    async def _resolve_model(self) -> str:
        if self.model is None:
            lst = await self.client.models.list()
            self.model = lst.data[0].id
        return self.model

    def structured_mode(self, req: Request) -> str:
        """What is actually sent to constrain the output: guided_json | json_schema | json_object | none."""
        if req.json_schema is not None:
            return "guided_json" if self.structured_output == "guided_json" else "json_schema"
        return "json_object" if req.json_mode else "none"

    def check_requests(self, reqs: list[Request]) -> None:
        """structured_output 'none' would silently drop a JSON schema or JSON mode that a request asks for (Report
        Score's original call uses JSON mode), while the cache key and the log still say it was sent."""
        if self.structured_output == "none":
            n = sum(r.json_schema is not None or r.json_mode for r in reqs)
            if n:
                raise ValueError(f"structured_output 'none' cannot send the JSON schema / JSON mode of {n} requests; "
                                 "use response_format or guided_json (configs/models.yaml vllm_defaults)")

    async def _one(self, req: Request, sem: asyncio.Semaphore) -> Response:
        model = await self._resolve_model()
        kwargs: dict[str, Any] = dict(model=model, messages=req.messages, temperature=req.temperature,
                                      max_tokens=req.max_tokens)
        if req.seed is not None:
            kwargs["seed"] = req.seed
        extra = dict(self.extra_body)
        if req.json_schema is not None and self.structured_output != "none":
            if self.structured_output == "guided_json":
                extra["guided_json"] = req.json_schema
            else:
                kwargs["response_format"] = {"type": "json_schema",
                                             "json_schema": {"name": "output", "schema": req.json_schema}}
        elif req.json_mode and self.structured_output != "none":  # 'none' + json_mode: refused by check_requests
            kwargs["response_format"] = {"type": "json_object"}
        if extra:
            kwargs["extra_body"] = extra
        err = None
        async with sem:
            for attempt in range(self.max_retries):
                t0 = time.perf_counter()
                try:
                    r = await self.client.chat.completions.create(**kwargs)
                    ch = r.choices[0]
                    u = r.usage
                    return Response(req.key, ch.message.content, True, None,
                                    getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0,
                                    time.perf_counter() - t0, ch.finish_reason, req.meta)
                except Exception as e:  # network / server errors: retry with backoff
                    err = f"{type(e).__name__}: {e}"
                    await asyncio.sleep(2 ** attempt)
        return Response(req.key, None, False, err, 0, 0, 0.0, None, req.meta)

    async def _run(self, reqs: list[Request], log_path: Path | None, desc: str) -> list[Response]:
        sem = asyncio.Semaphore(self.concurrency)
        tasks = [asyncio.create_task(self._one(r, sem)) for r in reqs]
        out: list[Response] = []
        by_key = {r.key: r for r in reqs}
        pbar = tqdm(total=len(tasks), desc=desc)
        buffer: list[dict] = []
        for fut in asyncio.as_completed(tasks):
            resp = await fut
            out.append(resp)
            pbar.update(1)
            if log_path is not None:
                rq = by_key[resp.key]
                buffer.append({
                    "key": resp.key, "ckey": rq.ckey, "model": self.model, "base_url": self.base_url,
                    "ns": self.ns, "server_id": self.server_id,
                    "messages": rq.messages, "temperature": rq.temperature, "max_tokens": rq.max_tokens,
                    "seed": rq.seed, "json_schema": rq.json_schema is not None, "json_mode": rq.json_mode,
                    "structured": self.structured_mode(rq),
                    "output": resp.text, "ok": resp.ok, "error": resp.error,
                    "prompt_tokens": resp.prompt_tokens, "completion_tokens": resp.completion_tokens,
                    "latency_s": round(resp.latency_s, 4), "finish_reason": resp.finish_reason, "meta": resp.meta,
                })
                if len(buffer) >= 200:
                    write_jsonl(log_path, buffer)
                    buffer = []
        if log_path is not None and buffer:
            write_jsonl(log_path, buffer)
        pbar.close()
        return out

    def run(self, reqs: list[Request], log_dir: Path | None = None, desc: str = "llm",
            skip_done: bool = True) -> tuple[list[Response], Path | None]:
        """Run requests; responses already logged in log_dir (same ckey, ok, same namespace) are skipped."""
        self.check_requests(reqs)
        done: set[str] = set()
        if log_dir is not None and skip_done:
            done = set(self.log_index(log_dir).where)
        todo = [r for r in reqs if r.ckey not in done]
        if not todo:
            return [], None
        log_path = timestamped(log_dir) if log_dir is not None else None
        return asyncio.run(self._run(todo, log_path, desc)), log_path


def load_logged(log_dir: Path) -> dict[str, dict]:
    """Latest successful logged response per logical key (any prompt version: inspection only)."""
    out: dict[str, dict] = {}
    for r in read_jsonl_dir(log_dir):
        if r.get("ok"):
            out[r["key"]] = r
    return out


def parse_json(text: str | None) -> dict | None:
    if not text:
        return None
    t = text.strip()
    if "</think>" in t:  # reasoning models: keep only the answer
        t = t.split("</think>", 1)[1].strip()
    if t.startswith("```"):
        t = t.strip("`")
        t = t[t.find("{"):] if "{" in t else t
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        a, b = t.find("{"), t.rfind("}")
        if a >= 0 and b > a:
            try:
                return json.loads(t[a:b + 1])
            except json.JSONDecodeError:
                return None
    return None


def strip_reasoning(text: str | None) -> str:
    if not text:
        return ""
    return text.split("</think>", 1)[1].strip() if "</think>" in text else text.strip()


def _finalized(manifest: dict, base_url: str) -> dict:
    """The manifest once finalize-manifest has recorded what the server resolved. A manifest loaded from
    outputs/servers that is not finalized yet (the server has just come up) is re-read for up to
    ECGMETA_FINALIZE_WAIT_S seconds (default 120); a server whose resolved settings contradict its plan is refused.
    A manifest dict without the 'finalized' key (passed in by the caller) is taken as is."""
    from ..runtime import load_server_manifest

    deadline = time.time() + float(os.environ.get("ECGMETA_FINALIZE_WAIT_S") or 120)
    while manifest.get("finalized") is False:
        manifest = load_server_manifest(str(manifest.get("server_id"))) or manifest
        if manifest.get("finalized") is not False:
            break
        if time.time() >= deadline:
            raise RuntimeError(f"server at {base_url} ({manifest.get('server_id')}): manifest not finalized (see "
                               "the .finalize log next to the vLLM log; scripts/serve_vllm.sh starts finalize-manifest)")
        time.sleep(2)
    if manifest.get("consistent") is False:
        raise RuntimeError(f"server at {base_url} ({manifest.get('server_id')}) contradicts its plan: "
                           f"{manifest.get('contradictions')}")
    return manifest


def client_for(role: str, base_url: str = "http://localhost:8000/v1", group: str = "judges", **kw) -> LLMClient:
    """Client for a model role in configs/models.yaml (judges.main, rewriters.main, ...). The server must have been
    started by scripts/serve_vllm.sh for exactly this role: its manifest is read through /v1/models and checked
    against models.yaml (model, revision). ECGMETA_ALLOW_UNVERIFIED_SERVER=1 skips this for a hand-started server;
    such calls get namespace 'unverified:<model id>' and never mix with verified ones."""
    from ..runtime import server_manifest

    cfg = models()[group][role]
    extra = cfg.get("extra_body") or {}
    if cfg.get("family") == "qwen" and "chat_template_kwargs" not in extra:
        extra = {**extra, "chat_template_kwargs": {"enable_thinking": False}}
    manifest = kw.pop("manifest", None)
    if manifest is None:
        try:
            manifest = server_manifest(base_url)
        except OSError as e:
            raise RuntimeError(f"no vLLM server at {base_url} ({e}): start it with scripts/serve_vllm.sh") from e
    if manifest is None:
        if os.environ.get("ECGMETA_ALLOW_UNVERIFIED_SERVER") != "1":
            raise RuntimeError(f"the server at {base_url} has no manifest in outputs/servers/: start it with "
                               f"scripts/serve_vllm.sh {group} {role}")
        cl = LLMClient(base_url=base_url, model=kw.pop("model", None), extra_body=extra, **kw)
        cl.ns = f"unverified:{cl.model or base_url}"
        return cl
    bad = []
    if (manifest.get("section"), manifest.get("key")) != (group, role):
        bad.append(f"it serves {manifest.get('section')}.{manifest.get('key')}")
    if manifest.get("hf_id") != cfg.get("hf_id") or str(manifest.get("revision")) != str(cfg.get("revision")):
        bad.append(f"its model {manifest.get('hf_id')}@{manifest.get('revision')} != {cfg.get('hf_id')}@"
                   f"{cfg.get('revision')}")
    if bad:
        raise RuntimeError(f"server at {base_url} is not {group}.{role}: " + "; ".join(bad))
    manifest = _finalized(manifest, base_url)
    kw.pop("model", None)
    return LLMClient(base_url=base_url, extra_body=extra, manifest=manifest,
                     expect={"section": group, "key": role}, **kw)


def run_collect(client: LLMClient, reqs: list[Request], log_dir: Path, desc: str) -> dict[str, dict]:
    """Run requests (skipping keys already logged OK) and return key -> logged-row-like dict for ALL
    requested keys. The log directory is scanned only when some keys were skipped."""
    resps, _ = client.run(reqs, log_dir=log_dir, desc=desc)
    out: dict[str, dict] = {}
    for r in resps:
        if r.ok:
            out[r.key] = {"output": r.text, "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens}
    want = {q.ckey: q.key for q in reqs if q.key not in out}
    if want:  # rows logged by earlier runs of exactly the same request, same namespace
        idx = client.log_index(log_dir)
        for ckey, k in want.items():
            row = idx.get(ckey)
            if row is not None:
                out[k] = row
    return out
