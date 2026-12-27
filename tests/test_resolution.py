import torch
import pytest

from orb import Orb, Panorama


@pytest.mark.parametrize(("width", "pass_width"), [(128, 128), (2112, 2048)])
def test_sky_passes_only_downscale(monkeypatch: pytest.MonkeyPatch, width: int, pass_width: int) -> None:
    sizes: list[tuple[int, int]] = []

    class MaskHead:
        device = torch.device("cpu")
        dtype = torch.float32
        num_tokens_range = (1, 2)

        def forward(self, image: torch.Tensor, **_: int) -> dict[str, torch.Tensor]:
            sizes.append((image.shape[-2], image.shape[-1]))
            return {"mask": image[:, :1]}

    model = Orb()
    monkeypatch.setattr(model.depth, "model", MaskHead())
    panorama = Panorama(torch.full((width // 2, width, 3), 0.25))
    sky = model.sky_mask(panorama)

    assert sizes == [(pass_width // 2, pass_width)] * 2
    assert sky.probability.shape == (width // 2, width)
    assert torch.allclose(sky.probability, panorama.rgb[..., 0])
