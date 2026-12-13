"""CPU-only regression tests for Wan 2.2 / Wan 2.1 text-embedding caching no_grad & offload guards."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn

from toolkit.dataloader_mixins import TextEmbeddingCachingMixin
from toolkit.models.wan21.wan21 import Wan21
from toolkit.prompt_utils import PromptEmbeds


class _TrackedModule(nn.Module):
    def __init__(self, attach_mm: bool = False):
        super().__init__()
        self.proj = nn.Linear(4, 4)
        self.to_calls: list[object] = []
        if attach_mm:
            self._memory_manager = object()

    @property
    def device(self):
        return self.proj.weight.device

    def to(self, *args, **kwargs):
        self.to_calls.append(args[0] if args else kwargs.get("device"))
        return self


def _make_wan_stub(*, low_vram: bool, te_managed: bool, dit_managed: bool):
    stub = Wan21.__new__(Wan21)
    stub.device_torch = torch.device("cuda:0")
    stub.torch_dtype = torch.bfloat16
    stub.model_config = SimpleNamespace(low_vram=low_vram)
    t1 = _TrackedModule(attach_mm=dit_managed)
    t2 = _TrackedModule(attach_mm=dit_managed)
    stub.model = SimpleNamespace(transformer_1=t1, transformer_2=t2)
    te = _TrackedModule(attach_mm=te_managed)
    seen = {}

    def fake_encode_prompt(prompt, **kwargs):
        seen["grad_enabled"] = torch.is_grad_enabled()
        seen["prompt"] = prompt
        return torch.zeros(1, 3, 4), None

    stub.pipeline = SimpleNamespace(text_encoder=te, encode_prompt=fake_encode_prompt)
    return stub, t1, t2, te, seen


def test_wan21_get_prompt_embeds_disables_grad_and_respects_memory_managers():
    stub, t1, t2, te, seen = _make_wan_stub(low_vram=True, te_managed=True, dit_managed=False)
    with patch("torch.cuda.is_available", return_value=False):
        with torch.enable_grad():
            res = stub.get_prompt_embeds("test prompt")

    assert isinstance(res, PromptEmbeds)
    assert seen["grad_enabled"] is False
    assert t1.to_calls == ["cpu"]
    assert t2.to_calls == ["cpu"]
    assert te.to_calls == []


def test_wan21_get_prompt_embeds_skips_offload_for_managed_dual_dit_and_moves_unmanaged_te():
    stub, t1, t2, te, seen = _make_wan_stub(low_vram=True, te_managed=False, dit_managed=True)
    with patch("torch.cuda.is_available", return_value=False):
        res = stub.get_prompt_embeds("hello")

    assert isinstance(res, PromptEmbeds)
    assert seen["grad_enabled"] is False
    assert t1.to_calls == []
    assert t2.to_calls == []
    assert te.to_calls == [torch.device("cuda:0")]


def test_cache_text_embeddings_calls_encode_prompt_under_no_grad(tmp_path):
    grad_states: list[bool] = []
    out_pt = tmp_path / "item_t_e.safetensors"

    class _FakeSD:
        device = "cpu"
        device_torch = torch.device("cpu")
        torch_dtype = torch.float32
        encode_first_frame_in_text_embeddings = False
        has_multiple_control_images = False

        def set_device_state_preset(self, preset):
            pass

        def encode_prompt(self, prompts):
            grad_states.append(torch.is_grad_enabled())
            return PromptEmbeds(torch.zeros(len(prompts), 2, 4))

    class _FakeItem:
        path = str(tmp_path / "img.png")
        caption = "a test caption"
        encode_control_in_text_embeddings = False
        control_path = None
        control_video_paths = None
        is_video = False
        dopsd_self_ref = False
        dataset_config = SimpleNamespace(
            diff_output_preservation=False,
            caption_dropout_rate=0.0,
            random_crop_percent=0.0,
            do_i2v=False,
        )

        def get_text_embedding_path(self, recalculate=False):
            return str(out_pt)

    item2 = _FakeItem()
    item2.path = str(tmp_path / "img2.png")
    item2.caption = "a second caption"
    out_pt2 = tmp_path / "img2_t_e.safetensors"
    item2.get_text_embedding_path = lambda recalculate=False: str(out_pt2)

    fake_ds = SimpleNamespace(
        dataset_path=str(tmp_path),
        dataset_config=SimpleNamespace(shuffle_tokens=False, random_triggers=None),
        file_list=[_FakeItem(), item2],
        sd=_FakeSD(),
        transform=None,
    )

    with patch("toolkit.dataloader_mixins._cache_file_is_usable", return_value=False), patch(
        "toolkit.dataloader_mixins._publish_cache_file",
        side_effect=lambda saver, path: None,
    ):
        with torch.enable_grad():
            TextEmbeddingCachingMixin.cache_text_embeddings(fake_ds)

    assert grad_states == [False, False, False]
