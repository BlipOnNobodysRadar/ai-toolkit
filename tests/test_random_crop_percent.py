"""random_crop_percent: config parsing, the crop window, and the per-access roll (works in loader workers, leaves
file_list and cached latents alone)."""
import random
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from toolkit.config_modules import DatasetConfig
from toolkit.data_loader import AiToolkitDataset, check_random_crop_caching
from toolkit.dataloader_mixins import BucketsMixin


def test_config_percent_and_fraction():
    assert DatasetConfig(folder_path="x", random_crop_percent=6).random_crop_percent == pytest.approx(0.06)
    cfg = DatasetConfig(folder_path="x", random_crop_percent=0.06, cache_latents_to_disk=True)
    assert cfg.random_crop and cfg.random_crop_percent == pytest.approx(0.06)
    assert not cfg.cache_latents_to_disk and not cfg.cache_latents
    assert not DatasetConfig(folder_path="x").random_crop


class FakeItem(SimpleNamespace):
    def load_and_process_image(self, transform):
        pass

    def load_caption(self, captions):
        pass


def make_item(cfg, base=(1024, 768), crop=(1024, 768)):
    return FakeItem(dataset_config=cfg, scale_to_width=base[0], scale_to_height=base[1],
                    base_scale_to_width=base[0], base_scale_to_height=base[1],
                    crop_width=crop[0], crop_height=crop[1], crop_x=0, crop_y=0, path="fake.png",
                    dataloader_transforms=None)


class FakeDataset:
    roll_random_crop = BucketsMixin.roll_random_crop
    _roll_crop_on_access = AiToolkitDataset._roll_crop_on_access
    _get_single_item = AiToolkitDataset._get_single_item

    def __init__(self, cfg, caching=False, n=1):
        self.dataset_config = cfg
        self.is_caching_latents = caching
        self.file_list = [make_item(cfg) for _ in range(n)]
        self.caption_dict = None
        self.transform = None


def test_window_covers_94_to_100_percent():
    cfg = DatasetConfig(folder_path="x", random_crop_percent=0.06)
    ds = FakeDataset(cfg)
    random.seed(0)
    for _ in range(500):
        item = make_item(cfg)
        ds.roll_random_crop(item)
        coverage = item.crop_width / item.scale_to_width
        assert 0.94 - 1e-3 <= coverage <= 1.0
        assert item.crop_height / item.scale_to_height == pytest.approx(coverage, abs=2e-3)
        assert 0 <= item.crop_x <= item.scale_to_width - item.crop_width
        assert 0 <= item.crop_y <= item.scale_to_height - item.crop_height


def test_zero_percent_keeps_scale():
    cfg = DatasetConfig(folder_path="x", random_crop=True)
    ds = FakeDataset(cfg)
    item = make_item(cfg, base=(1100, 768))
    ds.roll_random_crop(item)
    assert (item.scale_to_width, item.scale_to_height) == (1100, 768)
    assert 0 <= item.crop_x <= 76 and item.crop_y == 0


def test_access_rolls_the_copy_only():
    cfg = DatasetConfig(folder_path="x", random_crop_percent=0.06)
    ds = FakeDataset(cfg)
    random.seed(1)
    items = [ds._get_single_item(0) for _ in range(20)]
    seen = {(i.scale_to_width, i.crop_x) for i in items}
    assert len(seen) > 5
    stored = ds.file_list[0]
    assert (stored.scale_to_width, stored.crop_x) == (1024, 0)


def test_no_roll_when_latents_are_cached_or_crop_off():
    cfg = DatasetConfig(folder_path="x", random_crop_percent=0.06)
    cached = FakeDataset(cfg, caching=True)
    assert all(cached._get_single_item(0).scale_to_width == 1024 for _ in range(20))
    off = FakeDataset(DatasetConfig(folder_path="x"))
    assert all(off._get_single_item(0).scale_to_width == 1024 for _ in range(20))
    # plain random_crop keeps its one setup crop (legacy behaviour)
    legacy = FakeDataset(DatasetConfig(folder_path="x", random_crop=True))
    assert all((i.scale_to_width, i.crop_x) == (1024, 0) for i in (legacy._get_single_item(0) for _ in range(20)))


def test_pool_that_caches_latents_rejects_percent_crop():
    cropped = DatasetConfig(folder_path="a", random_crop_percent=0.06)
    cached = DatasetConfig(folder_path="b", cache_latents_to_disk=True)
    with pytest.raises(ValueError, match="random_crop_percent"):
        check_random_crop_caching([cropped, cached], is_caching_latents=True)
    check_random_crop_caching([cropped], is_caching_latents=False)
    check_random_crop_caching([cached], is_caching_latents=True)


class WorkerDataset(Dataset):
    def __init__(self, fake):
        self.fake = fake

    def __len__(self):
        return 8

    def __getitem__(self, i):
        item = self.fake._get_single_item(0)
        return item.scale_to_width, item.crop_x, item.crop_y


def test_rolls_reach_persistent_workers():
    # the old per-epoch re-roll ran in the main process, so persistent workers kept their first crop
    fake = FakeDataset(DatasetConfig(folder_path="x", random_crop_percent=0.06))
    loader = DataLoader(WorkerDataset(fake), batch_size=None, num_workers=2, persistent_workers=True)
    epochs = [[tuple(int(v) for v in x) for x in loader] for _ in range(3)]
    assert epochs[0] != epochs[1] or epochs[1] != epochs[2]


class BucketFake(BucketsMixin):
    def __init__(self, cfg, sizes):
        cfg.bucket_tolerance = 16  # the trainer sets this from the model's divisibility
        self.dataset_config = cfg
        self.batch_size = 1
        self.file_list = [FakeItem(dataset_config=cfg, width=w, height=h, is_audio_model=False, num_frames=1,
                                   path=f"{i}.png") for i, (w, h) in enumerate(sizes)]
        self.epoch_num = 0
        self.dataset_path = "fake"
        self.is_video = False


SIZES = [(1024, 1024), (1365, 1024), (1024, 1365), (1200, 900), (768, 1024)]


def lazy_dataset(cfg, sizes):
    from toolkit.lazy_file_list import LazyFileList

    ds = BucketFake(cfg, sizes)
    ds.file_list = LazyFileList()
    widths, heights = zip(*sizes)
    n = len(sizes)
    ds.file_list.add_source({"dataset_config": cfg}, [f"{i}.png" for i in range(n)], widths, heights,
                            [0] * n, [float("nan")] * n, [1] * n, [False] * n, [False] * n)
    return ds


@pytest.mark.parametrize("pct,square,expected", [
    (0, False, [11, 8, 7, 10, 6, 9, 0, 1, 5, 3, 2, 4]),
    (.25, False, [6, 1, 2, 11, 3, 8, 10, 7, 0, 4, 9, 5]),
    (.25, True, [6, 1, 2, 11, 3, 8, 10, 7, 0, 4, 9, 5]),
])
def test_lazy_seed_42_batch_order_matches_61471480(pct, square, expected):
    cfg = DatasetConfig(folder_path="x", resolution=512, random_crop=True, random_crop_percent=pct, square_crop=square)
    ds = lazy_dataset(cfg, [(512, 512)] * 12)
    random.seed(42)
    ds.setup_buckets(quiet=True)
    assert ds.batch_indices == [[i] for i in expected]


@pytest.mark.parametrize("pinned", [False, True])
def test_legacy_recorded_jitter_does_not_compound_after_restore(pinned):
    from training_extras.rawr_stochastic import ITEM_FIELDS, _dataset_state, _restore_dataset

    cfg = DatasetConfig(folder_path="x", resolution=512, random_crop_percent=.25, scale=.75)
    sizes = [(1024, 768)]
    uninterrupted = BucketFake(cfg, sizes)
    random.seed(42)
    uninterrupted.setup_buckets(quiet=True)
    old = uninterrupted.file_list[0]
    old.flip_x = old.flip_y = False
    uninterrupted.source_configs, uninterrupted.caption_dict = [cfg], None
    # 61471480 recorded the realized geometry and omitted the pre-zoom dimensions.
    saved = _dataset_state(uninterrupted)
    assert "base_scale_to_width" not in saved["items"][0]
    assert old.scale_to_width > old.base_scale_to_width
    ds = lazy_dataset(cfg, sizes)
    ds.source_configs, ds.caption_dict = [cfg], None
    ds.setup_buckets(quiet=True)
    if pinned:
        ds.file_list.pin(0, ds.file_list[0])
    _restore_dataset(ds, saved)
    restored = ds.file_list.get_for_load(0)
    assert restored.scale_to_width == old.scale_to_width
    assert restored.base_scale_to_width == old.base_scale_to_width
    for seed in (42, 97):
        random.seed(seed)
        uninterrupted.roll_random_crop(old)
        random.seed(seed)
        ds.roll_random_crop(restored)
        assert all(getattr(restored, k) == getattr(old, k) for k in ITEM_FIELDS)


@pytest.mark.parametrize("square", [False, True])
def test_setup_buckets_plain_random_crop_matches_main(monkeypatch, square):
    cfg = DatasetConfig(folder_path="x", random_crop=True, square_crop=square, resolution=1024)
    calls = []
    real = random.randint
    monkeypatch.setattr(random, "randint", lambda a, b: calls.append((a, b)) or real(a, b))
    ds = BucketFake(cfg, SIZES)
    ds.setup_buckets(quiet=True)
    if square:
        # main centres square crops even with random_crop on
        assert calls == []
        for item in ds.file_list:
            assert item.crop_x == max(0, int(item.scale_to_width / 2 - 1024 / 2))
    else:
        # main draws x and y for every item, zero slack included
        assert len(calls) == 2 * len(SIZES)
    assert all(not hasattr(i, "dataset_config") or i.dataset_config is cfg for i in ds.file_list)


def test_setup_buckets_percent_crop_window():
    cfg = DatasetConfig(folder_path="x", random_crop_percent=0.06, resolution=1024)
    random.seed(3)
    ds = BucketFake(cfg, SIZES)
    ds.setup_buckets(quiet=True)
    for item in ds.file_list:
        # the zoom over the bucket-fitted scale is at most 1 / 0.94 (bucket slack comes on top)
        assert 1.0 <= item.scale_to_width / item.base_scale_to_width <= 1 / 0.94 + 2e-3
        assert 1.0 <= item.scale_to_height / item.base_scale_to_height <= 1 / 0.94 + 2e-3
        assert 0 <= item.crop_x <= item.scale_to_width - item.crop_width
        assert 0 <= item.crop_y <= item.scale_to_height - item.crop_height
        assert (item.base_scale_to_width, item.base_scale_to_height) != (None, None)


# --- text-embedding caching guards (Astra's nit): the first-frame guard must fire on cache hits and misses, and
# explicit controls (encoded instead of the first frame) must stay accepted either way

class FakeEmbeds:
    def save(self, path):
        cache_hit(path)


def cache_hit(path):
    # a readable cache file: the caching pass rebuilds unreadable (e.g. empty, truncated) ones (P-01)
    from safetensors.torch import save_file
    save_file({"text_embed": torch.zeros(1)}, str(path))


class FakeSD:
    device = device_torch = "cpu"
    torch_dtype = None
    encode_first_frame_in_text_embeddings = True
    has_multiple_control_images = False

    def __init__(self):
        self.calls = []

    def set_device_state_preset(self, preset):
        pass

    def encode_prompt(self, caption, control_images=None, target_size=None):
        self.calls.append(control_images)
        return FakeEmbeds()


class TextItem(SimpleNamespace):
    def get_text_embedding_path(self, recalculate=False):
        return self.embed_path


class TextCacheFake:
    from toolkit.dataloader_mixins import TextEmbeddingCachingMixin
    cache_text_embeddings = TextEmbeddingCachingMixin.cache_text_embeddings
    del TextEmbeddingCachingMixin

    def __init__(self, item):
        self.dataset_path = "fake"
        self.file_list = [item]
        self.sd = FakeSD()
        self.transform = None


def text_item(tmp_path, pct=0.06, hit=False, control=None, control_videos=None, dopsd=False):
    cfg = DatasetConfig(folder_path="x", random_crop_percent=pct, do_i2v=True)
    embed = tmp_path / "item.safetensors"
    if hit:
        cache_hit(embed)
    return TextItem(dataset_config=cfg, caption="cap", is_video=True, path="clip.mp4", embed_path=str(embed),
                    encode_control_in_text_embeddings=control is not None or control_videos is not None,
                    control_path=control, control_video_paths=control_videos or [], dopsd_self_ref=dopsd,
                    crop_width=None, crop_height=None, dataloader_transforms=None)


@pytest.mark.parametrize("hit", [False, True])
def test_first_frame_embeds_reject_percent_crop(tmp_path, hit):
    ds = TextCacheFake(text_item(tmp_path, hit=hit))
    with pytest.raises(ValueError, match="i2v first-frame"):
        ds.cache_text_embeddings()
    assert ds.sd.calls == []


@pytest.mark.parametrize("hit", [False, True])
def test_explicit_controls_still_accepted(tmp_path, hit):
    from PIL import Image
    png = tmp_path / "ctrl.png"
    Image.new("RGB", (8, 8)).save(png)
    for item in (text_item(tmp_path, hit=hit, control=str(png)),
                 text_item(tmp_path, hit=hit, control_videos=["ref.mp4"])):
        ds = TextCacheFake(item)
        ds.cache_text_embeddings()
        assert item.is_text_embedding_cached
        # a hit encodes nothing; a miss encodes the explicit control, never the item's own first frame
        assert len(ds.sd.calls) == (0 if hit else 1)
        (tmp_path / "item.safetensors").unlink(missing_ok=True)
        if hit:
            cache_hit(tmp_path / "item.safetensors")


def test_first_frame_embeds_fine_without_percent_crop(tmp_path):
    ds = TextCacheFake(text_item(tmp_path, pct=0.0, hit=True))
    ds.cache_text_embeddings()
    assert ds.file_list[0].is_text_embedding_cached


def test_dopsd_self_ref_rejects_percent_crop(tmp_path):
    item = text_item(tmp_path, hit=True, control=None, dopsd=True)
    item.is_video = False  # image item: the first-frame guard doesn't apply, the D-OPSD one must
    with pytest.raises(ValueError, match="D-OPSD"):
        TextCacheFake(item).cache_text_embeddings()
