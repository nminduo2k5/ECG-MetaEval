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
