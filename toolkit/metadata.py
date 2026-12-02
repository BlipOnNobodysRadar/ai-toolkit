import json
from collections import OrderedDict
from io import BytesIO

from toolkit.async_saver import available_ram
import safetensors
from safetensors import safe_open

from info import software_meta
from toolkit.train_tools import addnet_hash_legacy
from toolkit.train_tools import addnet_hash_safetensors


def get_meta_for_safetensors(meta: OrderedDict, name=None, add_software_info=True) -> OrderedDict:
    # stringify the meta and reparse OrderedDict to replace [name] with name
    meta_string = json.dumps(meta)
    if name is not None:
        meta_string = meta_string.replace("[name]", name)
    save_meta = json.loads(meta_string, object_pairs_hook=OrderedDict)
    if add_software_info:
        save_meta["software"] = software_meta
    # safetensors can only be one level deep
    for key, value in save_meta.items():
        # if not float, int, bool, or str, convert to json string
        if not isinstance(value, str):
            save_meta[key] = json.dumps(value)
    # add the pt format
    save_meta["format"] = "pt"
    return save_meta


def add_model_hash_to_meta(state_dict, meta: OrderedDict) -> OrderedDict:
    """Precalculate the model hashes needed by sd-webui-additional-networks to
    save time on indexing the model later."""

    # Because writing user metadata to the file can change the result of
    # sd_models.model_hash(), only retain the training metadata for purposes of
    # calculating the hash, as they are meant to be immutable
    metadata = {k: v for k, v in meta.items() if k.startswith("ss_")}

    # The hash serialises the whole file in RAM first. For a large LoRA saved at training precision (an r512 RAWR
    # pair is about 20 GB) that copy can exhaust host memory mid-save, so skip the hash when the copy would take
    # more than half the available RAM, or when the allocation fails anyway (Windows commit limits are not what
    # psutil reports). Only sd-webui-additional-networks reads these keys. Drop any carried over from a source
    # file, so a skipped hash never leaves a stale one.
    meta.pop("sshs_model_hash", None)
    meta.pop("sshs_legacy_hash", None)
    size = sum(t.numel() * t.element_size() for t in state_dict.values())
    available = available_ram()
    if size * 2 > available:
        print(f"Skipping the model hash: it would serialise {size / 2**30:.1f} GiB in RAM "
              f"with {available / 2**30:.1f} GiB available")
        return meta

    try:
        bytes = safetensors.torch.save(state_dict, metadata)
    except BaseException as e:
        # Out of memory surfaces as MemoryError, or as a pyo3 PanicException when it happens inside safetensors.
        if not isinstance(e, MemoryError) and type(e).__name__ != "PanicException":
            raise
        print(f"Skipping the model hash: serialising {size / 2**30:.1f} GiB failed ({type(e).__name__})")
        return meta
    b = BytesIO(bytes)

    model_hash = addnet_hash_safetensors(b)
    legacy_hash = addnet_hash_legacy(b)
    meta["sshs_model_hash"] = model_hash
    meta["sshs_legacy_hash"] = legacy_hash
    return meta


def add_base_model_info_to_meta(
        meta: OrderedDict,
        base_model: str = None,
        is_v1: bool = False,
        is_v2: bool = False,
        is_xl: bool = False,
) -> OrderedDict:
    if base_model is not None:
        meta['ss_base_model'] = base_model
    elif is_v2:
        meta['ss_v2'] = True
        meta['ss_base_model_version'] = 'sd_2.1'

    elif is_xl:
        meta['ss_base_model_version'] = 'sdxl_1.0'
    else:
        # default to v1.5
        meta['ss_base_model_version'] = 'sd_1.5'
    return meta


def parse_metadata_from_safetensors(meta: OrderedDict) -> OrderedDict:
    parsed_meta = OrderedDict()
    for key, value in meta.items():
        try:
            parsed_meta[key] = json.loads(value)
        except json.decoder.JSONDecodeError:
            parsed_meta[key] = value
    return parsed_meta


def load_metadata_from_safetensors(file_path: str) -> OrderedDict:
    try:
        with safe_open(file_path, framework="pt") as f:
            metadata = f.metadata()
        return parse_metadata_from_safetensors(metadata)
    except Exception as e:
        print(f"Error loading metadata from {file_path}: {e}")
        return OrderedDict()
