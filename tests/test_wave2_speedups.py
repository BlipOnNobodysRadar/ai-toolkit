import pytest
import torch
from torch import nn

from toolkit.advanced_prompt_embeds import AdvancedPromptEmbeds
from toolkit.data_transfer_object.data_loader import DataLoaderBatchDTO
from toolkit.dto import DTO
from toolkit.ema import ExponentialMovingAverage
from toolkit.memory_management.manager import MemoryManager
from toolkit.regional_compile import compile_block


def test_offload_budget_exclusions_ties_and_order():
    def attach():
        model = nn.ModuleList([nn.Linear(4, 4, bias=False) for _ in range(6)])
        model[3].weight = model[0].weight
        model[5].weight = model[4].weight
        MemoryManager.attach(model, torch.device("cpu"), .5, [model[4].weight])
        assert model[3].weight is model[0].weight and model[5].weight is model[4].weight
        manager = model._memory_manager
        assert (manager.offloaded_bytes, manager.resident_bytes) == (64, 192)
        return [i for i, m in enumerate(model) if hasattr(m, "_layer_memory_manager")]
    assert attach() == attach() == [0, 3]


def test_generic_managed_layer_counts_auxiliary_state_as_resident():
    linear = nn.Linear(4, 4, bias=False)
    linear.register_buffer("calibration", torch.zeros(3))
    MemoryManager.attach(linear, torch.device("cpu"), 1)
    assert linear._memory_manager.offloaded_bytes == 64
    assert linear._memory_manager.resident_bytes == 12


def test_offloaded_views_keep_shared_storage_after_copy(monkeypatch):
    from toolkit.memory_management import manager_modules
    monkeypatch.setattr(manager_modules, "_ensure_cpu_pinned", lambda tensor: tensor.clone())
    linears = nn.ModuleList([nn.Linear(4, 4, bias=False) for _ in range(2)])
    linears[1].weight = nn.Parameter(linears[0].weight.T)
    MemoryManager.attach(linears, torch.device("cpu"), 1)
    a, b = (layer.weight for layer in linears)
    assert a.untyped_storage()._cdata == b.untyped_storage()._cdata
    assert b.stride() == a.T.stride()
    with torch.no_grad():
        a[0, 1].fill_(17)
    assert b[1, 0].item() == 17
    assert linears._memory_manager.offloaded_bytes == a.numel() * a.element_size()


def test_batch_pins_storage_and_nested_conditioning_without_expanding(monkeypatch):
    calls = []
    def pin(tensor):
        calls.append(tensor)
        return tensor.clone()
    monkeypatch.setattr(torch.Tensor, "pin_memory", pin)
    batch = DataLoaderBatchDTO.__new__(DataLoaderBatchDTO)
    batch._tensor = None
    batch._tensor_uint8 = torch.ones(1, dtype=torch.uint8)
    batch.latents = DTO(torch.ones(1), audio=torch.ones(2))
    batch.rejected_latents = torch.ones(2)
    batch.mask_tensor = torch.ones(1)
    batch.control_tensor_list = [[torch.ones(1)]]
    batch.prompt_embeds = AdvancedPromptEmbeds(text_embeds=[torch.ones(3)], text_token_tags=[torch.ones(2)])
    assert batch.pin_memory() is batch
    assert len(calls) == 8 and batch._tensor is None
    assert batch._tensor_uint8.dtype == torch.uint8 and batch.latents.audio.shape == (2,)


def test_foreach_ema_schedule_and_feedback(monkeypatch):
    params = [nn.Parameter(torch.zeros(i)) for i in (1, 3)]
    ema = ExponentialMovingAverage(params, use_num_updates=True)
    batches = []
    lerp = torch._foreach_lerp_
    def record(shadow, sources, weight):
        batches.append((len(shadow), weight))
        return lerp(shadow, sources, weight)
    monkeypatch.setattr(torch, "_foreach_lerp_", record)
    for p in params:
        p.data.fill_(1.)
    ema.update()
    assert batches == [(2, 1 - 2 / 11)]
    for shadow in ema.shadow_params:
        torch.testing.assert_close(shadow, torch.full_like(shadow, 1 - 2 / 11))
    ema.use_feedback = True
    ema.update()
    assert len(batches) == 1 and ema.num_updates == 2


def test_regional_compile_does_not_replay_mutating_partition(monkeypatch):
    from toolkit.regional_compile import _lower_partition
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    graph.output(graph.call_function(torch.ops.aten.add_.Tensor, (x, 1)))
    gm = torch.fx.GraphModule(nn.Module(), graph)
    disabled = []
    run = _lower_partition(gm, [torch.zeros(1)], disabled.append)
    x = torch.zeros(1)
    run([x])
    assert x.item() == 1 and disabled


def test_late_graph_break_failure_does_not_repeat_buffer_update(monkeypatch):
    from torch._inductor import compile_fx

    class Counter(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("count", torch.zeros(1))

        def forward(self, x):
            self.count.add_(1)
            torch._dynamo.graph_break()
            return x + self.count

    segments = []
    def backend(graph, inputs, **kwargs):
        segments.append(graph)
        if len(segments) == 2:
            raise RuntimeError("second segment failed")
        return graph.forward

    monkeypatch.setattr(compile_fx, "compile_fx", backend)
    block = Counter()
    original = block.forward
    assert compile_block(block, "counter", mode="default", dynamic=False, fullgraph=False)
    with pytest.raises(torch._dynamo.exc.TorchDynamoException, match="second segment failed"):
        block(torch.ones(1))
    assert len(segments) == 2 and block.count.item() == 1
    assert block.forward == original


@pytest.mark.parametrize("feedback", [False, True])
def test_ema_parked_shadow_moves_update_and_only_writes_back_feedback(feedback):
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

    # Fake devices enforce dispatch's device checks without allocating on a GPU.
    with FakeTensorMode() as mode:
        p = FakeTensor(mode, torch.empty(2, device="meta"), torch.device("cuda:0"))
        ema = ExponentialMovingAverage([p], decay=.5, use_feedback=feedback, feedback_rate=.25)
        ema.shadow_params = [torch.zeros(2)]
        version = p._version
        ema.update()
        assert (p._version > version) == feedback
        assert ema.shadow_params[0].device.type == "cpu"

    # Real CPU arithmetic also checks low-precision shadow writeback.
    p = nn.Parameter(torch.tensor([4.]))
    ema = ExponentialMovingAverage([p], decay=.5, use_feedback=feedback, feedback_rate=.25)
    ema.shadow_params = [torch.zeros(1, dtype=torch.bfloat16)]
    ema.update()
    assert ema.shadow_params[0].item() == 2 and p.item() == (3 if feedback else 4)


@pytest.mark.parametrize("failure", ["none", "forward", "backward", "forward_kernel", "backward_kernel"])
def test_in_place_compile_with_aot_fallback(monkeypatch, failure):
    from torch._inductor import compile_fx
    from functorch.compile import make_boxed_func
    calls = []
    def lower(gm, args, **kw):
        stage = "backward" if kw.get("is_backward") else "forward"
        calls.append(stage)
        if stage == failure:
            raise RuntimeError("injected lowering failure: " + stage)
        if failure == stage + "_kernel":
            def fail_at_launch(*inputs):
                raise RuntimeError("injected first kernel failure: " + stage)
            return make_boxed_func(fail_at_launch)
        return make_boxed_func(gm.forward)
    monkeypatch.setattr(compile_fx, "compile_fx_inner", lower)
    block = nn.Sequential(nn.Linear(3, 2), nn.Sigmoid())
    original = block.forward
    x = torch.randn(2, 3, requires_grad=True)
    expected = torch.autograd.grad(original(x).sum(), (x, *block.parameters()))
    keys, params = list(block.state_dict()), list(block.parameters())
    assert compile_block(block, "test", mode="default", dynamic=False, fullgraph=True)
    actual = torch.autograd.grad(block(x).sum(), (x, *block.parameters()))
    assert "forward" in calls
    if failure != "forward":
        assert "backward" in calls
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want)
    if failure != "none":
        assert block.forward == original
    assert list(block.state_dict()) == keys and all(x is y for x, y in zip(params, block.parameters()))
    block[0]._layer_memory_manager = object()
    assert not compile_block(block, "managed", mode="default", dynamic=False, fullgraph=True)


def test_krea_broadcast_mask_and_selective_checkpoint(monkeypatch):
    from extensions_built_in.diffusion_models.krea2.src import mmdit as k
    q, key, v = [torch.randn(2, 2, 5, 16, requires_grad=True) for _ in range(3)]
    live = torch.tensor([[1,1,1,0,0], [1,1,0,1,0]], dtype=torch.bool)
    dense = k.attention(q, key, v, k._mask(live))
    small = k.attention(q, key, v, live[:, None, None, :])
    torch.testing.assert_close(small, dense)
    for lhs, rhs in zip(torch.autograd.grad(small.sum(), (q,key,v)), torch.autograd.grad(dense.sum(), (q,key,v))):
        torch.testing.assert_close(lhs, rhs)
    cfg = k.SingleMMDiTConfig(features=16, tdim=8, txtdim=16, heads=1, multiplier=2,
                              layers=3, patch=1, channels=4, txtheads=1, txtkvheads=1)
    model = k.SingleStreamDiT(cfg)
    model.enable_gradient_checkpointing()
    model.checkpoint_every_n = 2
    calls = []
    real = k.checkpoint
    def record(block, *args, **kwargs):
        calls.append((block, args[3].shape))
        return real(block, *args, **kwargs)
    monkeypatch.setattr(k, "checkpoint", record)
    args = (torch.randn(1, 3, 4), torch.randn(1, 2, 1, 16), torch.ones(1),
            torch.zeros(1, 5, 3), torch.tensor([[1,0,1,1,0]], dtype=torch.bool))
    out = model(*args)
    out.sum().backward()
    assert calls == [(model.blocks[i], (1,1,1,256)) for i in [0,2]]
    assert not out[:, -1].any()
    calls.clear()
    model(*args, reflen=1, isolate_refs=True)
    assert calls[0][1] == (1,1,256,256)
