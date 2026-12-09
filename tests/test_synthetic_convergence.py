import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from Adam.GradientIsomap import GradientIsomap
from data.synthetic_geometries import helicoid, s_curve
from regularizator.GraphRegTrainer import GraphRegTrainer
from utils.fps_implementation import memory_efficient_fps


@pytest.fixture
def numpy_seed():
    state = np.random.get_state()
    np.random.seed(7)
    yield
    np.random.set_state(state)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GradientIsomap currently requires CUDA")
def test_gradient_isomap_learns_s_curve_geometry(tmp_path, monkeypatch, numpy_seed):
    points, targets = s_curve(n_samples=49, normalize=False)
    points = (points - points.mean(axis=0)) / points.std(axis=0).max()
    targets = (targets - targets.min()) / (targets.max() - targets.min())
    landmarks = memory_efficient_fps(points, n_samples=16, batch_size=32)
    features = torch.as_tensor(points[landmarks], dtype=torch.float32, device="cuda")
    labels = torch.as_tensor(targets[landmarks], dtype=torch.float32, device="cuda")

    # Keep real training and checkpoint writes while skipping figure rendering.
    monkeypatch.setattr("Adam.GradientIsomap.create_visualization", lambda *args: None)
    epochs = 6
    with torch.random.fork_rng():
        torch.manual_seed(7)
        trainer = GradientIsomap(
            features, labels, latent_len=2, n_neighbors=6, epochs=epochs,
            plot_convergence=False, checkpoint_each=epochs - 1, save_checkpoint_matrix=True,
            logs_folder=tmp_path, stop_criteria_value=0.0,
        )
        trainer.train(use_init_assumption=True)

    losses = pd.read_csv(tmp_path / "convergence_log.csv")["Loss"].to_numpy()
    assert len(losses) == epochs and np.isfinite(losses).all()
    assert losses[-1] < 0.2 * np.var(targets[landmarks])

    history = tmp_path / "checkpoints_history"
    first = np.load(history / "0_epoch_distance_matrix.npy")
    last = np.load(history / f"{epochs - 1}_epoch_distance_matrix.npy")
    assert np.isfinite(last).all()
    assert np.max(np.abs(last - first)) > 1e-4


def test_graph_regularized_regressor_reduces_validation_error(tmp_path, numpy_seed):
    points, _ = helicoid(n_samples=81, normalize=False)
    points = (points - points.mean(axis=0)) / points.std(axis=0).max()
    targets = points @ np.array([0.6, -0.2, 0.35])
    order = np.random.default_rng(7).permutation(len(points))
    train_indices, val_indices = order[:64], order[64:]
    train_points, val_points = points[train_indices], points[val_indices]
    train_targets, val_targets = targets[train_indices], targets[val_indices]

    landmarks = memory_efficient_fps(train_points, n_samples=32, batch_size=16)
    landmark_points = train_points[landmarks]
    distances = np.linalg.norm(landmark_points[:, None] - landmark_points[None, :], axis=-1)
    model = nn.Linear(3, 1, dtype=torch.float64)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.15)
    epochs = 24
    trainer = GraphRegTrainer(
        train_points, train_targets, distances, landmarks, model, nn.MSELoss(), optimizer,
        val_features=val_points, val_targets=val_targets, device="cpu",
        num_epochs=epochs, batch_size=16, cache_folder=tmp_path,
    )
    trainer.train()

    val_losses = trainer.convergence_history["val_loss"]
    graph_losses = trainer.convergence_history["graph_loss"]
    assert len(val_losses) == len(graph_losses) == epochs
    assert np.isfinite(val_losses).all() and np.isfinite(graph_losses).all()
    assert graph_losses[-1] > 0
    assert val_losses[-1] < 0.05 * np.mean(val_targets ** 2)
