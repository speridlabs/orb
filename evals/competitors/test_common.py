import numpy as np

from evals.competitors.common import affine_disparity_score, score_depth


def test_score_depth_when_prediction_has_known_scale() -> None:
    gt = np.array([[1.0, 2.0], [4.0, 8.0]], dtype=np.float32)
    pred = gt * 2.0
    sky = np.array([[False, False], [False, True]])

    score = score_depth(pred, gt, sky)

    assert score.metric_absrel == 1.0
    assert score.metric_delta1 == 0.0
    assert score.median_scale == 0.5
    assert score.median_absrel == 0.0
    assert score.median_delta1 == 1.0
    assert np.isclose(score.log_scale, 0.5)
    assert np.isclose(score.log_absrel, 0.0)
    assert score.log_delta1 == 1.0
    assert score.excluded_fraction == 0.25
    assert score.valid_fraction == 0.75


def test_score_depth_when_ratio_equals_threshold_excludes_delta1() -> None:
    gt = np.ones((1, 2), dtype=np.float32)
    pred = np.array([[1.25, 1.0]], dtype=np.float32)

    score = score_depth(pred, gt, np.zeros_like(gt, dtype=bool))

    assert score.metric_delta1 == 0.5


def test_affine_disparity_score_when_disparity_has_scale_and_shift() -> None:
    gt = np.array([[1.0, 2.0], [4.0, 8.0]], dtype=np.float32)
    disparity = 3.0 / gt + 0.2
    sky = np.zeros_like(gt, dtype=bool)

    score = affine_disparity_score(disparity, gt, sky)

    assert np.isclose(score.scale, 1.0 / 3.0)
    assert np.isclose(score.shift, -0.2 / 3.0)
    assert np.isclose(score.absrel, 0.0, atol=1e-6)
    assert score.delta1 == 1.0
