import copy
import gc
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from extensions_built_in.diffusion_models.krea2.krea2 import Krea2Model, SingleStreamDiT
from extensions_built_in.diffusion_models.minimax_h3.minimax_h3 import MinimaxH3Model, MiniMaxH3Transformer
from toolkit.util.ostris_quant import convert_linear_to_ostris, get_ostris_quantizer


@pytest.mark.parametrize("holder,transformer,protected", [
    (Krea2Model, SingleStreamDiT, "txtfusion.projector"),
    (MinimaxH3Model, MiniMaxH3Transformer, "*adaln_proj*"),
])
def test_post_load_quantizer_receives_concrete_policy(monkeypatch, holder, transformer, protected):
    from toolkit.util import quantize
    calls = []
    monkeypatch.setattr(quantize, "quantize_module", lambda *args, **kwargs: calls.append(kwargs))
    model = transformer.__new__(transformer)
    nn.Module.__init__(model)
    model.aitk_post_load(qtype="uint4", exclude_quant_modules=["user*"])
    assert calls[0]["exclude"] == ["user*", *holder.get_quantization_exclude_modules(None)]
    assert protected in calls[0]["exclude"]
    assert calls[0]["block_names"] == ["blocks"]


@pytest.mark.parametrize("target,pooled", [("blocks.0", False), ("missing", False), ("blocks.0", True)])
def test_h3_training_assistant_survives_real_linear_replacement(tmp_path, monkeypatch, target, pooled):
    from toolkit.models.v2.pool import ComponentPool

    model = MiniMaxH3Transformer.__new__(MiniMaxH3Transformer)
    nn.Module.__init__(model)
    shipped = nn.Linear(128, 128, bias=False)
    model.blocks = nn.ModuleList([shipped])
    assert convert_linear_to_ostris(shipped, get_ostris_quantizer("uint4"))
    model.aitk_is_quantized = True

    path = tmp_path / "assistant.safetensors"
    save_file({f"diffusion_model.{target}.lora_A.weight": torch.ones(1, 128),
               f"diffusion_model.{target}.lora_B.weight": torch.ones(128, 1)}, str(path))
    if pooled:
        monkeypatch.setattr(ComponentPool, "current", ComponentPool())
        monkeypatch.setattr(MiniMaxH3Transformer, "_load_single_file", lambda *a, **kw: copy.deepcopy(model))
    class StopAfterTransformer(Exception):
        pass

    class Holder:
        load_model = MinimaxH3Model.load_model
        load_training_adapter = MinimaxH3Model.load_training_adapter
        convert_lora_weights_before_load = MinimaxH3Model.convert_lora_weights_before_load
        # RL-001 moved the TE load + aitk_post_load into this helper; the _load_text_encoder stub still stops inside it
        _load_and_prepare_text_encoder = MinimaxH3Model._load_and_prepare_text_encoder
        lora_keys_use_comfy_prefix = True
        target_lora_modules = ["MiniMaxH3Transformer"]
        model_config = SimpleNamespace(assistant_lora_path=str(path))
        device_torch = torch.device("cpu")
        torch_dtype = torch.float32
        print_and_status_update = staticmethod(lambda msg: None)

        def _load_transformer(self):
            self.transformer = MiniMaxH3Transformer.load_model(str(path)) if pooled else model
            return self.transformer

        def component_load_kwargs(self, kind):
            return dict(qtype=None, device=self.device_torch)

        def _load_text_encoder(self):
            raise StopAfterTransformer

    holder = Holder()
    if target == "missing":
        with pytest.raises(ValueError, match="no matching target"):
            holder.load_model()
        return
    with pytest.raises(StopAfterTransformer):
        holder.load_model()
    final = holder.transformer.blocks[0]
    assert type(final) is nn.Linear and final is not shipped
    x = torch.ones(1, 128)
    active = final(x)
    holder.assistant_lora.is_active = False
    base = final(x)
    torch.testing.assert_close(active - base, torch.full_like(base, 128.0))
    holder.assistant_lora.is_active = True
    torch.testing.assert_close(active, final(x))
    if pooled:
        del holder
        gc.collect()
        next_holder = Holder()
        next_holder.model_config = SimpleNamespace(assistant_lora_path=None)
        with pytest.raises(StopAfterTransformer):
            next_holder.load_model()
        torch.testing.assert_close(next_holder.transformer.blocks[0](x), base)
        assert next_holder.transformer.blocks[0] is not final
