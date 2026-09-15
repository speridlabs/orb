import torch
import pytest
import numpy as np

from orb.errors import InvalidPanoramaError, UnsupportedInputError

from orb.types import Panorama


def test_panorama_requires_two_to_one() -> None:
    with pytest.raises(InvalidPanoramaError): Panorama(torch.zeros(64, 100, 3))


def test_parse_accepts_uint8_arrays_and_chw_tensors() -> None:
    array = (np.random.default_rng(0).random((32, 64, 3)) * 255).astype(np.uint8)
    parsed = Panorama.parse(array, "cpu")
    assert parsed.rgb.max() <= 1.0
    chw = Panorama.parse(torch.rand(3, 32, 64), "cpu")
    assert tuple(chw.rgb.shape) == (32, 64, 3)


def test_parse_rejects_unknown_types() -> None:
    with pytest.raises(UnsupportedInputError): Panorama.parse(object(), "cpu")


def test_limit_only_shrinks(panorama: Panorama) -> None:
    assert panorama.limit(1024) is panorama
    assert panorama.limit(64).width == 64
