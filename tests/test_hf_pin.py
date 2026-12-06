"""Models loaded in Python come from the pinned commit, with PyTorch weights only (no network needed)."""
from __future__ import annotations

import pytest

from ecgmeta.hf_pin import local_snapshot, pinned, select_files


def test_select_files_prefers_safetensors_and_skips_other_frameworks():
    xlmr = ["config.json", "model.safetensors", "pytorch_model.bin", "tf_model.h5", "flax_model.msgpack",
            "onnx/model.onnx", "onnx/config.json", "sentencepiece.bpe.model", "tokenizer.json", "README.md"]
    assert select_files(xlmr) == ["config.json", "model.safetensors", "sentencepiece.bpe.model", "tokenizer.json"]
    bert = ["config.json", "pytorch_model.bin", "flax_model.msgpack", "vocab.txt", "tokenizer_config.json"]
    assert select_files(bert) == ["config.json", "pytorch_model.bin", "tokenizer_config.json", "vocab.txt"]
    shards = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "model.safetensors.index.json",
              "pytorch_model-00001-of-00002.bin", "tokenizer.model", "config.json"]
    assert "pytorch_model-00001-of-00002.bin" not in select_files(shards)
    assert {"model.safetensors.index.json", "tokenizer.model"} <= set(select_files(shards))


def test_unpinned_revision_warns_and_falls_back_to_the_name():
    assert not pinned("TODO") and not pinned(None) and pinned("b968826d")
    with pytest.warns(UserWarning):
        assert local_snapshot("org/model", "TODO") == "org/model"


def test_consolidated_safetensors_is_taken_alone_with_the_chat_template():
    # rajpurkarlab/medgemma-4b-it-crimson: a stale index names shards that are not in the repo
    crimson = ["model.safetensors", "model.safetensors.index.json", "config.json", "chat_template.jinja",
               "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json",
               "README.md", ".gitattributes"]
    got = select_files(crimson)
    assert "model.safetensors.index.json" not in got and "chat_template.jinja" in got
    assert got == ["chat_template.jinja", "config.json", "generation_config.json", "model.safetensors",
                   "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json"]


def test_vllm_ready_dir_hides_a_stale_index(tmp_path):
    from ecgmeta.hf_pin import vllm_ready_dir

    snap = tmp_path / "models--org--m" / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    for n in ("model.safetensors", "model.safetensors.index.json", "config.json"):
        (snap / n).write_text(n)
    try:
        (tmp_path / "probe").symlink_to(snap / "config.json")
    except OSError:
        pytest.skip("symlinks not permitted here (Windows without developer mode); vLLM runs on Linux")
    import shutil
    from pathlib import Path

    out = Path(vllm_ready_dir(str(snap)))
    try:
        assert out != snap and sorted(p.name for p in out.iterdir()) == ["config.json", "model.safetensors"]
        assert (out / "config.json").resolve() == (snap / "config.json").resolve()
        snap2 = tmp_path / "other" / "models--org--m" / "snapshots" / "abc123"  # same link-directory name
        snap2.mkdir(parents=True)
        for n in ("model.safetensors", "model.safetensors.index.json", "config.json"):
            (snap2 / n).write_text(n + " 2")
        out2 = Path(vllm_ready_dir(str(snap2)))
        assert out2 == out and (out2 / "config.json").read_text() == "config.json 2"  # links re-pointed
    finally:
        shutil.rmtree(out, ignore_errors=True)
    (snap / "model.safetensors.index.json").unlink()
    assert vllm_ready_dir(str(snap)) == str(snap)
