import ctypes
import gc
import os
import weakref
from collections import defaultdict
from contextlib import ExitStack
from threading import RLock

import torch
from .manager_modules import (
    LinearLayerMemoryManager,
    ConvLayerMemoryManager,
    OstrisLinearLayerMemoryManager,
    EmbeddingLayerMemoryManager,
    _DEVICE_STATE,
    _configure_transfers,
    _get_device_state,
    _move_own_param,
    _storage_device,
    _ensure_cpu_pinned,
    _pinned_ostris_source,
    trim_active_prefetch_on_oom,
)

from toolkit.print import print_acc

LINEAR_MODULES = [
    "Linear",
    "LoRACompatibleLinear",
    "QLinear",
    'OstrisLinear',
]
CONV_MODULES = [
    "Conv2d",
    "LoRACompatibleConv",
    "QConv2d",
]


def _storage_bytes(tensor):
    # Tensor subclasses (e.g. torchao) can have several packed physical tensors.
    if hasattr(tensor, "__tensor_flatten__"):
        names, _ = tensor.__tensor_flatten__()
        for name in names:
            yield from _storage_bytes(getattr(tensor, name))
    else:
        storage = tensor.untyped_storage()
        yield storage._cdata, storage.nbytes()


def _moves_to_cpu(manager_type, is_buffer, name):
    if manager_type is EmbeddingLayerMemoryManager:
        return is_buffer or name == "weight"
    if manager_type is OstrisLinearLayerMemoryManager:
        return is_buffer or name == "bias"
    return manager_type is not None and not is_buffer and name in ("weight", "bias")


def _offload_plan(root, fraction, ignore):
    """Choose whole tied groups in registration order against the eligible byte budget."""
    if not 0 <= fraction <= 1:
        raise ValueError("offload_percent must be in [0, 1]")
    ignored = {child for obj in ignore if isinstance(obj, torch.nn.Module) for child in obj.modules()}
    excluded_storage = {key for obj in ignore if isinstance(obj, torch.Tensor)
                        for key, size in _storage_bytes(obj)}
    parent = {}
    sizes = {}
    owners = {}
    movable_storage = set()
    resident_storage = set()
    managers = {}
    resident = set()
    aliases = defaultdict(list)
    views = defaultdict(list)

    def group(module):
        while parent[module] is not module:
            parent[module] = parent[parent[module]]
            module = parent[module]
        return module

    for module in root.modules():
        parent[module] = module
        kind = module.__class__.__name__
        if kind in LINEAR_MODULES:
            managers[module] = (OstrisLinearLayerMemoryManager if getattr(module, "is_ostris_quantized", False)
                                else LinearLayerMemoryManager)
        elif kind in CONV_MODULES:
            managers[module] = ConvLayerMemoryManager
        elif isinstance(module, torch.nn.Embedding) and module.weight.numel() * module.weight.element_size() > 64 * 1024 * 1024:
            managers[module] = EmbeddingLayerMemoryManager
        if module not in managers or module in ignored:
            resident.add(module)
        for table in (module._parameters, module._buffers):
            for name, tensor in table.items():
                if tensor is None:
                    continue
                aliases[id(tensor)].append((table, name))
                if type(tensor) in (torch.Tensor, torch.nn.Parameter) and tensor.layout == torch.strided:
                    views[tensor.untyped_storage()._cdata].append((table, name))
                for key, size in _storage_bytes(tensor):
                    sizes[key] = size
                    movable = _moves_to_cpu(managers.get(module), table is module._buffers, name)
                    (movable_storage if movable else resident_storage).add(key)
                    if key in excluded_storage:
                        resident.add(module)
                    previous = owners.setdefault(key, module)
                    parent[group(module)] = group(previous)

    excluded = {group(m) for m in resident}
    # A custom layer may register auxiliary state in addition to its bouncing
    # weights. A resident auxiliary alias must also keep its tied owner resident.
    excluded.update(group(owners[key]) for key in movable_storage & resident_storage)
    weights = defaultdict(int)
    for key, module in owners.items():
        if key in movable_storage:
            weights[group(module)] += sizes[key]
    candidates = list(dict.fromkeys(group(m) for m in managers if group(m) not in excluded))
    target = sum(weights[g] for g in candidates) * fraction
    selected = set()
    offloaded = 0
    for g in candidates:
        size = weights[g]
        if offloaded + size <= target:
            selected.add(g)
            offloaded += size
    tied_views = []
    for refs in views.values():
        if len({id(table[name]) for table, name in refs}) > 1:
            # Snapshot aliased views before pinning or device moves split their storage.
            first = refs[0][0][refs[0][1]]
            storage = first.untyped_storage()
            raw = torch.empty(0, device=first.device, dtype=torch.uint8).set_(storage, 0, (storage.nbytes(),), (1,))
            layouts = [(table, name, table[name].storage_offset(), table[name].shape, table[name].stride())
                       for table, name in refs]
            tied_views.append((raw, layouts))
    return ({m: manager for m, manager in managers.items() if group(m) in selected},
            offloaded, sum(sizes.values()) - offloaded, [a for a in aliases.values() if len(a) > 1], tied_views)


class MemoryManager:
    _cuda_managers = defaultdict(weakref.WeakSet)
    _attachment_lock = RLock()

    def __init__(
        self,
        module: torch.nn.Module,
        process_device: torch.device = torch.device("cpu"),
    ):
        self.state = None
        self.slab_ring = None
        self.packable = set()
        self.module: torch.nn.Module = module
        self.process_device: torch.device = process_device
        self.resident_modules: list[torch.nn.Module] = []

    def memory_managed_to(self, *args, **kwargs):
        # the manager owns placement: the resident (unmanaged/ignore) set must
        # live on the compute device for forwards to work. Legacy parking
        # gestures (.to("cpu") between phases) would strand it there — the
        # swapped .device property keeps reporting the compute device, so no
        # holder heal ever brings it back. Honor device moves only TO the
        # compute device; skip the device part of anything else (dtype
        # handling below is unaffected).
        target_device = kwargs.get("device", None)
        for arg in args:
            if isinstance(arg, (torch.device, str)) and not isinstance(arg, torch.dtype):
                try:
                    target_device = torch.device(arg)
                except (TypeError, RuntimeError):
                    pass
        if target_device is not None:
            target_device = torch.device(target_device)
            if target_device.type == self.process_device.type == "cuda" and target_device.index is None:
                target_device = torch.device("cuda", torch.cuda.current_device())
        if target_device == self.process_device:
            self._place_resident(self.process_device)
        # check for a dtype argument
        dtype = None
        if "dtype" in kwargs:
            dtype = kwargs["dtype"]
        elif len(args) > 0:
            for i, arg in enumerate(args):
                if isinstance(arg, torch.dtype):
                    dtype = arg
                    break
        if dtype is not None:
            return self.module._mm_to(dtype=dtype)
        return self.module

    def _place_resident(self, device):
        for child in self.resident_modules:
            manager_type = type(child._layer_memory_manager) if hasattr(child, "_layer_memory_manager") else None
            for name, param in list(child.named_parameters(recurse=False)):
                if _moves_to_cpu(manager_type, False, name):
                    continue
                if name in getattr(child, "_cpu_master_parameter_names", ()):
                    param.data = _ensure_cpu_pinned(param.data).detach()
                elif _storage_device(param) != device:
                    _move_own_param(child, name, param, device)
            for name, buf in child.named_buffers(recurse=False):
                if not _moves_to_cpu(manager_type, True, name) and buf.device != device:
                    child._buffers[name] = buf.to(device)

    @classmethod
    def attach(
        cls,
        module: torch.nn.Module,
        device: torch.device,
        offload_percent: float = 1.0,
        ignore_modules: list[torch.nn.Module] = []
    ):
        with cls._attachment_lock, ExitStack() as rollback:
            cls._attach(module, device, offload_percent, ignore_modules, rollback, set())
            rollback.pop_all()

    @classmethod
    def _attach(cls, module, device, offload_percent, ignore_modules, rollback, attaching):
        if hasattr(module, "_memory_manager") or module in attaching:
            return
        attaching.add(module)

        device = torch.device(device)
        prefetch = os.environ.get("AITK_OFFLOAD_PREFETCH", "auto")
        if device.type == "cuda" and prefetch not in ("auto", "1", "0"):
            raise ValueError("AITK_OFFLOAD_PREFETCH must be auto, 1 or 0")
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        plan, offloaded, resident, aliases, tied_views = _offload_plan(module, offload_percent, ignore_modules)
        manager = cls(module, device)
        rollback.callback(manager._rollback_attach, aliases, tied_views)

        if plan and device.type == "cuda":
            manager.state = _get_device_state(device)
        if device.type == "cuda":
            cls._cuda_managers[device].add(manager)
        if manager.state and os.environ.get("AITK_COALESCED_OSTRIS_H2D", "1") == "1":
            # Shared registrations and aliased views must keep their storage topology.
            tied = {id(table[name]) for refs in aliases for table, name in refs}
            tied.update(id(table[name]) for _, layouts in tied_views for table, name, *_ in layouts)
            manager.packable = {m for m, kind in plan.items() if kind is OstrisLinearLayerMemoryManager
                                and not any(id(t) in tied for t in (*m._buffers.values(), m.bias))}
        manager.offloaded_bytes, manager.resident_bytes = offloaded, resident
        print_acc(f"Layer offload: {offloaded:,} offloaded bytes, {resident:,} resident bytes "
                  f"({len(plan)} managed layers)")
        for child in module.modules():
            layer_manager = plan.get(child)
            if layer_manager is not None:
                layer_manager.attach(child, manager)
                ara_ref = getattr(child, "ara_lora_ref", None)
                if ara_ref is not None and ara_ref() is not None:
                    cls._attach(ara_ref(), device, 1.0, (), rollback, attaching)

        # Generic linear/conv managers bounce weight and bias only. Any additional
        # direct state stays on the compute device, including buffers on managed layers.
        manager.resident_modules = list(module.modules())
        manager._place_resident(device)

        quant_tables = {id(table) for child, kind in plan.items()
                        if device.type == "cuda" and kind is OstrisLinearLayerMemoryManager
                        for table in (child._parameters, child._buffers)}
        for raw, layouts in tied_views:
            table, name, *_ = layouts[0]
            target = table[name]
            if all(t[n].untyped_storage()._cdata == target.untyped_storage()._cdata for t, n, *_ in layouts):
                continue
            raw = raw.to(target.device)
            if any(id(table) in quant_tables for table, *_ in layouts):
                raw = _pinned_ostris_source(raw)
            elif target.is_pinned():
                raw = _ensure_cpu_pinned(raw)
            for table, name, offset, shape, strides in layouts:
                tensor = table[name]
                tensor.data = tensor.new_empty(0).set_(raw.untyped_storage(), offset, shape, strides)

        # Quantized tensor moves may replace a Parameter; reconnect every tied registration.
        for registrations in aliases:
            table, name = registrations[0]
            canonical = table[name]
            for alias_table, alias_name in registrations[1:]:
                alias_table[alias_name] = canonical

        if manager.state:
            _configure_transfers(manager, [child._layer_memory_manager for child in plan
                                           if plan[child] is not EmbeddingLayerMemoryManager],
                                 prefetch)

        manager._publish_attachment()

    def _publish_attachment(self):
        module = self.module
        module._memory_manager = self
        # override the to method to handle memory management
        module._mm_to = module.to
        module.to = self.memory_managed_to

        # a fully offloaded module's parameters all live on cpu, which makes
        # ModelMixin.device (and pipelines deriving their execution device
        # from it) report "cpu" and plant latents/timesteps there. Report the
        # compute device instead via an in-place subclass (same class-swap
        # pattern as OstrisLinear/adopt_component); detach() restores it.
        try:
            module._mm_orig_class = module.__class__
            managed_cls = type(
                module.__class__.__name__,
                (module.__class__,),
                {
                    "device": property(
                        lambda self: self._memory_manager.process_device,
                        lambda self, value: self.__dict__.__setitem__(
                            "_mm_device_shadow", value
                        ),
                    )
                },
            )
            # transformers keys per-class registries (e.g. the hidden-states
            # capture specs) by str(model.__class__); make the subclass
            # stringify identically so those lookups still hit
            managed_cls.__module__ = module.__class__.__module__
            managed_cls.__qualname__ = module.__class__.__qualname__
            module.__class__ = managed_cls
        except TypeError:
            # exotic class layouts (__slots__ etc.): keep the original class
            module._mm_orig_class = None

    def _rollback_attach(self, aliases, tied_views):
        # Keep successful CPU pinning reusable. Undo this attempt's ownership
        # and forward wrappers, including nested ARA roots via the same stack.
        module = self.module
        for child in module.modules():
            layer = getattr(child, "_layer_memory_manager", None)
            if layer is not None and layer.manager is self:
                self._unhook_layer(child, layer)
        # Pinning can split a tied registration or a view before attach reaches
        # its normal alias reconciliation. Restore topology before a retry plans.
        for raw, layouts in tied_views:
            for table, name, offset, shape, strides in layouts:
                tensor = table[name]
                tensor.data = torch.empty(0, dtype=tensor.dtype, device=raw.device).set_(
                    raw.untyped_storage(), offset, shape, strides)
        for refs in aliases:
            first_table, first_name = refs[0]
            for table, name in refs[1:]:
                table[name] = first_table[first_name]
        self._close()
        if getattr(module, "_memory_manager", None) is not self:
            return
        if getattr(module, "_mm_orig_class", None) is not None:
            module.__class__ = module._mm_orig_class
        module.__dict__.pop("_mm_orig_class", None)
        if hasattr(module, "_mm_to"):
            module.to = module._mm_to
            del module._mm_to
        del module._memory_manager

    @staticmethod
    def _unhook_layer(child, layer):
        original = getattr(layer, "_original_forward", None)
        if original is not None:
            if hasattr(child, "ara_lora_ref"):
                ara = child.ara_lora_ref()
                if ara is not None:
                    ara.org_forward = original
            else:
                child.forward = original
        del child._layer_memory_manager
        child.__dict__.pop("_memory_management_device", None)
        child.__dict__.pop("_is_memory_managed", None)
        for param in child.parameters(recurse=False):
            param.__dict__.pop("_is_memory_managed", None)

    def trim_prefetch_on_oom(self):
        """Release this manager's speculative auto slot after a recoverable OOM."""
        if self.slab_ring is not None:
            self.slab_ring.trim_prefetch_on_oom()

    def _close(self):
        if self.slab_ring is not None:
            pool = self.slab_ring
            with pool.lock:
                pool.trim(0)
                pool.retries = None
                self.state["slab_rings"].discard(pool)
            self.slab_ring = None
        if self.state:
            self.state["forward"].discard()
            self.state["backward"].discard()
        device = self.process_device
        owners = self._cuda_managers.get(device)
        if owners is not None:
            owners.discard(self)
            if not owners:
                del self._cuda_managers[device]
                state = _DEVICE_STATE.pop(device, {})
                transfer = state.get("transfer_stream")
                if transfer is not None:
                    # On-demand slots can still be in use on a compute stream.
                    for event in (*state["forward"].free, *state["backward"].free):
                        transfer.wait_event(event)
                    transfer.synchronize()
                    state["transfer_grad_stream"].synchronize()

    @classmethod
    def detach(cls, module: torch.nn.Module):
        """
        Reverse of attach(). Moves unmanaged modules back to CPU, restores the
        original .to() and forward methods on all child layers, unpins CPU weight
        tensors, and clears the global CUDA device state.

        Call this before unloading/replacing a module that had attach() applied.
        """
        if not hasattr(module, "_memory_manager"):
            return

        if getattr(module, "_mm_orig_class", None) is not None:
            module.__class__ = module._mm_orig_class
            del module._mm_orig_class

        module._memory_manager._close()
        module._memory_manager._place_resident(torch.device("cpu"))

        if hasattr(module, "_mm_to"):
            module.to = module._mm_to
            del module._mm_to

        del module._memory_manager

        for child in module.modules():
            lmm = getattr(child, "_layer_memory_manager", None)
            if lmm is None:
                continue

            cls._unhook_layer(child, lmm)

            for param_name in ("weight", "bias"):
                # read _parameters directly: OstrisLinear.weight is a property that
                # materializes a full dequantized weight on access
                param = child._parameters.get(param_name, None)
                if param is None or not isinstance(param, torch.nn.Parameter):
                    continue
                try:
                    if param.data.is_pinned():
                        param.data = param.detach().clone()
                except Exception:
                    pass

            if getattr(child, "is_ostris_quantized", False):
                # move quantized buffers home and unpin them (clone drops pinning)
                for buf_name, buf in list(child._buffers.items()):
                    if buf is None:
                        continue
                    try:
                        if buf.device.type != "cpu":
                            buf = buf.to("cpu")
                        if buf.is_pinned():
                            buf = buf.clone()
                        child._buffers[buf_name] = buf
                    except Exception:
                        pass

        torch.cuda.empty_cache()

    @classmethod
    def free(cls, module: torch.nn.Module):
        """
        Detach memory management (if attached) and destroy the module's weights
        by moving them to the meta device.

        Unlike detach(), nothing is staged back to CPU first: to('meta') frees
        each storage from wherever it currently lives, so no transient host
        allocation is made for data that is about to be discarded, and pinned
        tensors are freed without the clone that unpinning requires. Freed
        pinned storages land in torch's caching host allocator, not the OS;
        call release_cached_memory() afterward to get the RSS back.
        """
        if hasattr(module, "_memory_manager"):
            module._memory_manager._close()
            if hasattr(module, "_mm_to"):
                module.to = module._mm_to
                del module._mm_to

            del module._memory_manager

            for child in module.modules():
                lmm = getattr(child, "_layer_memory_manager", None)
                if lmm is None:
                    continue

                cls._unhook_layer(child, lmm)

        # bypass any overridden/nopped-out .to() so the storages are actually freed
        torch.nn.Module.to(module, "meta")
        torch.cuda.empty_cache()

    @classmethod
    def release_cached_memory(cls):
        """
        Return freed memory to the OS. Freed pinned-host storages sit in
        torch's caching host allocator and freed pageable memory sits in
        glibc's arenas; neither shows up as reclaimed RSS without an
        explicit flush. Call after free()ing a large module.
        """
        gc.collect()
        torch.cuda.empty_cache()

        # torch's pinned-host cache; private API, name varies by torch version.
        # Skipped on MPS: it segfaults there (pytorch/pytorch#197561), not catchable
        on_mps = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
        if not on_mps:
            for fn_name in ("_accelerator_emptyHostCache", "_host_emptyCache"):
                fn = getattr(torch._C, fn_name, None)
                if fn is not None:
                    try:
                        fn()
                        break
                    except Exception:
                        pass

        # glibc keeps freed arenas mapped; CDLL(None) resolves malloc_trim in
        # the running process where glibc is present and fails cleanly on
        # macOS/musl
        try:
            ctypes.CDLL(None).malloc_trim(0)
        except Exception:
            pass
