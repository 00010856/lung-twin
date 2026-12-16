import numpy as np
import torch

from lungtwin.dataset import N_POINTS, make_split
from lungtwin.models import MLP, LSTMNet


def test_dataset_is_reproducible():
    a, b = make_split(20, seed=7), make_split(20, seed=7)
    assert np.array_equal(a["X"], b["X"]) and np.array_equal(a["y"], b["y"])


def test_splits_do_not_share_patients():
    a, b = make_split(50, seed=1), make_split(50, seed=2)
    assert not np.isin(a["y"][:, 0], b["y"][:, 0]).any()


def test_least_squares_column_is_close_to_truth():
    d = make_split(50, seed=5)
    err = np.median(np.abs(d["ls"] - d["y"]) / d["y"], axis=0)
    assert (err < 0.02).all()


def test_models_output_two_values():
    x, s = torch.randn(4, 3, N_POINTS), torch.randn(4, 2)
    assert MLP()(x, s).shape == (4, 2)
    assert LSTMNet()(x, s).shape == (4, 2)
