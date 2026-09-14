import pytest
import torch

from orb.types import Panorama


@pytest.fixture
def panorama() -> Panorama:
    return Panorama(torch.rand(64, 128, 3, generator=torch.Generator().manual_seed(0)))
