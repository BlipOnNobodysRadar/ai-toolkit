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


def regional_backend(mode, on_fallback=None):
    """Share a Dynamo backend across repeated blocks, including checkpoint recomputations."""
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

        return compile_fx(graph, inputs, inner_compile=lower, config_patches=list_mode_options(mode))

    return backend


def compile_block(block, name, *, mode, dynamic, fullgraph, backend=None):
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
        backend = regional_backend(mode, disable)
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


def compile_transformer_blocks(model, block_paths, *, mode, dynamic, fullgraph):
    """Install regional forwards after placement and adapter attachment."""
    backend = regional_backend(mode)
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
