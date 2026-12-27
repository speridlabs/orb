import torch
import pytest
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from dataclasses import fields

from orb.stages.align import warp
from orb.stages.fuse.lsmr import lsmr
from orb.stages.fuse import observations
from orb.stages.split import icosphere_rig
from orb.stages.fuse.operator import LeastSquares, gradient_x_block, gradient_y_block, laplacian_block

from orb.types import Rig, Views


@pytest.mark.parametrize("with_normals", [False, True])
def test_fusion_chunks_before_projection(monkeypatch: pytest.MonkeyPatch, with_normals: bool) -> None:
    rig = icosphere_rig(42)
    generator = torch.Generator().manual_seed(0)
    shape = (len(rig), 8, 8)
    distance = 1 + torch.rand(shape, generator=generator)
    valid = torch.rand(shape, generator=generator) > 0.3
    normal = torch.randn(*shape, 3, generator=generator)
    views = Views(distance, valid, normal, rig, (32, 16))
    projected: list[int] = []
    project = warp.project_views

    def record_projection(dirs: torch.Tensor, rig: Rig) -> tuple[torch.Tensor, torch.Tensor]:
        projected.append(len(rig))
        return project(dirs, rig)

    monkeypatch.setattr(warp, "project_views", record_projection)
    full = observations.accumulate(views, 32, 16, with_normals)
    assert projected == [42]
    projected.clear()
    monkeypatch.setattr(observations, "views_that_fit", lambda *_: 5)
    chunked = observations.accumulate(views, 32, 16, with_normals)

    assert projected == [5] * 8 + [2]
    for field in fields(full):
        assert torch.allclose(getattr(chunked, field.name), getattr(full, field.name), atol=1e-5), field.name


def test_lsmr_matches_scipy() -> None:
    rng = np.random.default_rng(0)
    tall_identity = sp.vstack([sp.eye(150, format="csr"), sp.csr_matrix((250, 150))])
    a = sp.random(400, 150, density=0.05, rng=rng, format="csr") + tall_identity
    b = rng.standard_normal(400)
    reference = spl.lsmr(a, b, atol=1e-8, btol=1e-8)[0]
    dense = torch.tensor(a.toarray(), dtype=torch.float64)
    solution, _ = lsmr(lambda v: dense @ v, lambda u: dense.T @ u, torch.tensor(b), None, 150, atol=1e-8, btol=1e-8)
    assert np.abs(solution.numpy() - reference).max() < 1e-8


def test_operator_adjoint() -> None:
    height, width = 8, 16
    index = torch.arange(height * width).reshape(height, width)
    weight = torch.rand(height, width)
    blocks = [
        gradient_x_block(index, weight, torch.zeros(height, width)),
        gradient_y_block(index, weight[:-1], torch.zeros(height - 1, width)),
        laplacian_block(index, weight, torch.zeros(height, width)),
    ]
    system = LeastSquares(blocks, height * width)
    v, u = torch.randn(height * width), torch.randn(system.rhs.numel())
    assert torch.allclose((system.matvec(v) * u).sum(), (v * system.rmatvec(u)).sum(), atol=1e-4)


def test_gradient_rows_recover_a_linear_ramp() -> None:
    height, width = 6, 12
    index = torch.arange(height * width).reshape(height, width)
    target = torch.arange(height, dtype=torch.float32)[:, None].expand(height, width)
    gy = target[:-1] - target[1:]
    blocks = [gradient_y_block(index, torch.ones(height - 1, width), gy)]
    system = LeastSquares(blocks, height * width)
    solution, _ = lsmr(system.matvec, system.rmatvec, system.rhs, None, height * width, atol=1e-10, btol=1e-10)
    recovered = solution.reshape(height, width)
    assert torch.allclose(recovered - recovered[0], target - target[0], atol=1e-4)
