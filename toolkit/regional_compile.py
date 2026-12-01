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
        nonlocal first
        if not first:
            return compiled(args)
        try:
            out = compiled(list(args))
        except torch.OutOfMemoryError:
            raise
        except Exception as error:
            disable(error)
            return fallback(args)
        first = False
        return out

    run._boxed_call = True
    return run


def compile_block(block, name, *, mode, dynamic, fullgraph):
    if any(any(hasattr(m, attr) for attr in ("_hf_hook", "_layer_memory_manager", "_memory_manager"))
           for m in block.modules()):
        return False
    original = block.forward

    def disable(error):
        block.forward = original
        print_acc(f"Regional compile disabled for {name}: {error}")

    def backend(graph, inputs):
        from torch._inductor import list_mode_options
        from torch._inductor.compile_fx import compile_fx

        def lower(partition, examples, **kwargs):
            return _lower_partition(partition, examples, disable, **kwargs)

        return compile_fx(graph, inputs, inner_compile=lower, config_patches=list_mode_options(mode))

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
