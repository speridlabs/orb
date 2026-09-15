import torch
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from orb.stages.fuse.lsmr import lsmr
from orb.stages.fuse.operator import LeastSquares, gradient_x_block, gradient_y_block, laplacian_block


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
