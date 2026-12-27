import torch

from orb.stages.align.warp import project_views
from orb.stages.split import Split, crop_size, icosphere_rig

from orb.types import Panorama
from orb.types import erp_directions


def test_icosphere_rig_covers_the_sphere() -> None:
    rig = icosphere_rig(42, 90.0)
    _, inside = project_views(erp_directions(256, 128, "cpu"), rig)
    assert len(rig) == 42
    assert int(inside.sum(0).min()) >= 5


def test_crop_size_follows_fov_and_clamps() -> None:
    assert crop_size(256, 90.0) == 256
    assert crop_size(2048, 90.0) == 512
    assert crop_size(4096, 90.0) == 1024
    assert crop_size(4096, 120.0) == 1344
    assert crop_size(8192, 90.0) == 2048
    assert crop_size(12288, 90.0) == 2048


def test_split_resamples_a_constant_panorama_exactly() -> None:
    panorama = Panorama(torch.full((64, 128, 3), 0.25))
    crops = Split(icosphere_rig(12, 90.0))(panorama)
    assert tuple(crops.images.shape) == (12, 3, 256, 256)
    assert torch.allclose(crops.images, torch.full_like(crops.images, 0.25))
