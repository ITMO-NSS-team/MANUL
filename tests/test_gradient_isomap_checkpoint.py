import numpy as np
import pandas as pd
import pytest
import torch

from Adam.GradientIsomap import GradientIsomap
from Adam.Isomap import IsomapNN


@pytest.fixture
def scheduled_training(tmp_path, monkeypatch):
    def make_trainer(offsets, checkpoint_each, stop_criteria_value):
        offsets_by_epoch = iter(offsets)
        snapshots = []

        class ScheduledTask:
            def __init__(self, features, targets, latent_len, **kwargs):
                self.targets = targets
                self.offset = next(offsets_by_epoch)

            def train(self):
                pass

            def model(self, embedding):
                coordinate = embedding[:, 0]
                # Set a known loss while keeping a gradient through the actual Isomap layer.
                return self.targets + self.offset + (coordinate - coordinate.detach())

        def record_isomap(*args, **kwargs):
            isomap = IsomapNN(*args, **kwargs)

            def record_forward(model, _inputs, _embedding):
                snapshots.append((model.layer.detach().clone(), model.distances_matrix.detach().clone()))

            isomap.register_forward_hook(record_forward)
            return isomap

        def skip_rendering(*args):
            assert args[-2] is not None

        monkeypatch.setattr('Adam.GradientIsomap.IntrinsicNN', ScheduledTask)
        monkeypatch.setattr('Adam.GradientIsomap.IsomapNN', record_isomap)
        monkeypatch.setattr('Adam.GradientIsomap.create_visualization', skip_rendering)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        points = torch.tensor([[0.0, 0.0], [1.0, 0.3], [0.7, 1.5], [2.3, 0.8]], device=device)
        targets = points.new_tensor([0.0, 0.25, 0.5, 1.0])
        trainer = GradientIsomap(
            points, targets, latent_len=2, n_neighbors=3, epochs=len(offsets),
            plot_convergence=False, logs_folder=tmp_path, checkpoint_each=checkpoint_each,
            stop_criteria_value=stop_criteria_value,
        )
        return trainer, snapshots

    return make_trainer


@pytest.mark.parametrize(('interval', 'stop_at', 'losses'), [
    pytest.param(1, -1.0, [9.0, 1.0, 4.0], id='training-past-best'),
    pytest.param(None, -1.0, [9.0, 1.0, 4.0], id='final-checkpoint-only'),
    pytest.param(10, 1.5, [9.0, 1.0], id='early-stop'),
])
def test_best_checkpoint_matches_the_epoch_with_lowest_loss(tmp_path, scheduled_training, interval, stop_at, losses):
    trainer, snapshots = scheduled_training((3.0, 1.0, 2.0), interval, stop_at)
    trainer.train(use_init_assumption=True)

    assert pd.read_csv(tmp_path / 'convergence_log.csv')['Loss'].tolist() == losses
    expected_weights, expected_distances = snapshots[1]
    saved_weights = torch.load(tmp_path / 'best_isomap_model.pt', map_location='cpu', weights_only=True)
    torch.testing.assert_close(saved_weights['layer'], expected_weights.cpu(), rtol=0, atol=0)
    if len(losses) == 3:
        assert not torch.equal(snapshots[2][0], expected_weights)
    assert trainer.best_epoch == 1
    assert trainer.best_loss == 1.0

    saved_distances = torch.from_numpy(np.load(tmp_path / 'best_distance_matrix.npy'))
    restored = IsomapNN(torch.cdist(trainer.features, trainer.features), n_components=2, n_neighbors=3)
    restored.load_state_dict(saved_weights, strict=True)
    with torch.no_grad():
        expected_embedding = restored()
        torch.testing.assert_close(restored.distances_matrix.cpu(), saved_distances, rtol=0, atol=0)
        torch.testing.assert_close(trainer.best_distances_matrix, expected_distances, rtol=0, atol=0)
        torch.testing.assert_close(trainer.best_isomap_model.dist_matrix_, restored.dist_matrix_)
        torch.testing.assert_close(torch.pdist(trainer.best_isomap_model()), torch.pdist(expected_embedding))


def test_training_without_finite_loss_does_not_save_best_checkpoint(tmp_path, scheduled_training):
    trainer, _ = scheduled_training((float('nan'), float('inf')), 1, -1.0)
    with pytest.raises(RuntimeError, match='no finite loss'):
        trainer.train(use_init_assumption=True)

    assert not (tmp_path / 'best_isomap_model.pt').exists()
    assert not (tmp_path / 'best_distance_matrix.npy').exists()
