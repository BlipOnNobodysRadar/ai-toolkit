"""Compile resident block forwards without wrapping the module or its parameters."""
import copy

import torch

from toolkit.print import print_acc


def _lower_partition(graph, inputs, disable, **kwargs):
    from functorch.compile import make_boxed_func
    from torch._inductor.compile_fx import compile_fx_inner

    # Inductor may rewrite its input graph even when lowering fails.
    eager = torch.fx.GraphModule(graph, copy.deepcopy(graph.graph))
    fallback = make_boxed_func(eager.forward)
    # FX partitions normally carry mutations as functional outputs. A remaining
    # explicit mutation cannot safely be replayed after a partial kernel failure.
    if any(getattr(getattr(node.target, "_schema", None), "is_mutable", False)
           for node in eager.graph.nodes):
        disable("partition contains an explicit mutation")
        return fallback
    try:
        compiled = compile_fx_inner(graph, inputs, **kwargs)
    except torch.OutOfMemoryError:
        raise
    except Exception as error:
        disable(error)
        return fallback

    first = True

    def run(args):
        nonlocal first, compiled
        if not first:
            return compiled(args)
        try:
            out = compiled(list(args))
        except torch.OutOfMemoryError:
            raise
        except Exception as error:
            disable(error)
            compiled = fallback
            out = fallback(args)
        first = False
        return out

    run._boxed_call = True
    return run


def regional_backend(mode, on_fallback=None, *, cudagraphs=True):
    """Share a Dynamo backend across repeated blocks, including checkpoint recomputations.

    ``cudagraphs=False`` keeps the mode's Inductor options (fusion, autotuning) but drops the CUDA Graph capture
    that ``reduce-overhead`` / ``max-autotune`` add. Activation offloading needs this: CUDA Graph Trees hands graph
    outputs out on raw-pointer storages that cannot be resized, so an offloaded block input coming out of a graphed
    block could never be freed in place."""
    if on_fallback is None:
        # Retain the AOT partition and its saved-tensor contract. Switching a
        # block to raw eager between forward and checkpoint replay can change
        # which tensors the non-reentrant checkpoint sees.
        def on_fallback(error):
            print_acc(f"Regional compile partition using eager: {error}")

    def backend(graph, inputs):
        from torch._inductor import list_mode_options
        from torch._inductor.compile_fx import compile_fx

        def lower(partition, examples, **kwargs):
            return _lower_partition(partition, examples, on_fallback, **kwargs)

        patches = dict(list_mode_options(mode))
        if not cudagraphs:
            patches["triton.cudagraphs"] = False
        return compile_fx(graph, inputs, inner_compile=lower, config_patches=patches)

    return backend


def uses_cudagraphs(mode):
    """Whether an Inductor mode string would wrap compiled regions in CUDA graphs."""
    from torch._inductor import list_mode_options

    return bool(list_mode_options(mode).get("triton.cudagraphs", False))


def compile_block(block, name, *, mode, dynamic, fullgraph, backend=None, cudagraphs=True):
    # The layer manager stages buffers, records stream events and restores
    # CPU aliases in finally. Keep its entire enclosing block eager.
    if any(any(hasattr(m, attr) for attr in ("_hf_hook", "_layer_memory_manager", "_memory_manager"))
           for m in block.modules()):
        return False
    original = block.forward

    def disable(error):
        block.forward = original
        print_acc(f"Regional compile disabled for {name}: {error}")

    if backend is None:
        # the default call shape is kept so callers that stub regional_backend(mode, on_fallback) keep working
        backend = regional_backend(mode, disable) if cudagraphs else regional_backend(mode, disable, cudagraphs=False)
    try:
        compiled = torch.compile(original, backend=backend, dynamic=dynamic, fullgraph=fullgraph)
    except Exception as error:
        disable(error)
        return False

    def forward(*args, **kwargs):
        try:
            return compiled(*args, **kwargs)
        except torch._dynamo.exc.TorchDynamoException as error:
            disable(error)
            # A graph break may already have committed an earlier segment's mutations.
            raise

    block.forward = forward
    return True


def compile_transformer_blocks(model, block_paths, *, mode, dynamic, fullgraph, cudagraphs=True):
    """Install regional forwards after placement and adapter attachment. ``cudagraphs=False`` compiles the blocks
    without CUDA Graph capture (required when their inputs are activation-offloaded)."""
    backend = regional_backend(mode) if cudagraphs else regional_backend(mode, cudagraphs=False)
    originals = []
    try:
        for path in block_paths or (
            "layers", "transformer_blocks", "single_transformer_blocks", "double_stream_blocks",
            "single_stream_blocks", "double_blocks", "single_blocks", "blocks",
        ):
            blocks = model
            for part in path.split("."):
                blocks = getattr(blocks, part, None)
            if not hasattr(blocks, "__len__"):
                continue
            for index, block in enumerate(blocks):
                if isinstance(block, torch.nn.Module):
                    original = block.forward
                    if compile_block(block, f"{path}.{index}", mode=mode, dynamic=dynamic,
                                     fullgraph=fullgraph, backend=backend):
                        originals.append((block, original))
    except Exception:
        for block, original in reversed(originals):
            block.forward = original
        raise
    return originals
