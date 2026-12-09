import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from regularizator.GraphRegTrainer import GraphRegTrainer


@pytest.fixture
def make_trainer():
    def build(cache_folder, num_epochs, with_validation=False):
        features = np.array([[0.0], [2.0], [3.0], [7.0], [10.0]])
        targets = np.zeros(len(features))
        model = nn.Linear(1, 1, bias=False, dtype=torch.float64)
        nn.init.ones_(model.weight)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
        return GraphRegTrainer(
            train_features=features,
            train_target=targets,
            weights_matrix=np.ones((len(features), len(features))) - np.eye(len(features)),
            base_indices=np.arange(len(features)),
            model=model,
            criterion=nn.MSELoss(),
            optimizer=optimizer,
            val_features=features[:2] if with_validation else None,
            val_targets=targets[:2] if with_validation else None,
            num_epochs=num_epochs,
            batch_size=2,
            device='cpu',
            cache_folder=cache_folder,
        )

    return build


@pytest.mark.parametrize('train_kwargs', [
    pytest.param({}, id='default'),
    pytest.param({'adaptive_lambda': False}, id='false'),
    pytest.param({'adaptive_lambda': None}, id='none'),
])
def test_epoch_means_and_fixed_lambdas_are_logged(tmp_path, make_trainer, train_kwargs):
    trainer = make_trainer(tmp_path, num_epochs=2)
    trainer.train(**train_kwargs)

    # The final batch has one example and contributes its own mean like the other batches.
    model_mean = np.mean([2.0, 29.0, 100.0])
    graph_mean = np.mean([1.0, 4.0, 0.0]) * np.exp(-1)
    expected = {
        'epoch': [1, 2],
        'model_loss': [model_mean] * 2,
        'graph_loss': [graph_mean] * 2,
        'combined_loss': [model_mean + graph_mean] * 2,
        'model_lambda': [1.0] * 2,
        'graph_lambda': [1.0] * 2,
    }
    recorded = pd.read_csv(tmp_path / 'convergence_log.csv')
    for key, values in expected.items():
        np.testing.assert_allclose(trainer.convergence_history[key], values)
        np.testing.assert_allclose(recorded[key], values)
    assert recorded['val_loss'].isna().all()


def test_sobol_lambdas_are_logged_from_the_first_epoch_using_them(tmp_path, monkeypatch, make_trainer):
    calls = []

    def estimate(combined_losses, model_losses, graph_losses):
        calls.append((combined_losses.copy(), model_losses.copy(), graph_losses.copy()))
        return 0.5, 0.75

    monkeypatch.setattr('regularizator.GraphRegTrainer.get_adaptive_lambda_sobol', estimate)
    trainer = make_trainer(tmp_path, num_epochs=8)
    trainer.train(adaptive_lambda='sobol', adaptive_lambda_window=5)

    history = trainer.convergence_history
    assert calls == [tuple(history[key][:6] for key in ('combined_loss', 'model_loss', 'graph_loss'))]
    recorded = pd.read_csv(tmp_path / 'convergence_log.csv')
    assert recorded['model_lambda'].tolist() == [1.0] * 6 + [0.5] * 2
    assert recorded['graph_lambda'].tolist() == [1.0] * 6 + [0.75] * 2
    np.testing.assert_allclose(
        recorded['combined_loss'],
        recorded['model_lambda'] * recorded['model_loss'] + recorded['graph_lambda'] * recorded['graph_loss'],
    )


@pytest.mark.parametrize('adaptive_lambda', [False, None, 'sobol'])
def test_early_stopping_logs_only_completed_epochs(tmp_path, monkeypatch, make_trainer, adaptive_lambda):
    monkeypatch.setattr('regularizator.GraphRegTrainer.get_adaptive_lambda_sobol', lambda *_: (0.5, 0.75))
    trainer = make_trainer(tmp_path, num_epochs=105, with_validation=True)
    trainer.train(adaptive_lambda=adaptive_lambda, adaptive_lambda_window=5, early_stopping_patience=1)

    history = trainer.convergence_history
    assert len(history['epoch']) == 101
    assert all(len(values) == 101 for values in history.values())
    recorded = pd.read_csv(tmp_path / 'convergence_log.csv')
    assert recorded['epoch'].tolist() == list(range(1, 102))
    assert recorded['model_lambda'].iloc[-1] == (0.5 if adaptive_lambda == 'sobol' else 1.0)
    assert recorded['graph_lambda'].iloc[-1] == (0.75 if adaptive_lambda == 'sobol' else 1.0)


def test_metrics_are_available_without_writing_a_cache(tmp_path, monkeypatch, make_trainer):
    monkeypatch.chdir(tmp_path)
    trainer = make_trainer(cache_folder=None, num_epochs=1)
    trainer.train()

    assert trainer.convergence_history['model_lambda'] == [1.0]
    assert trainer.convergence_history['graph_lambda'] == [1.0]
    assert not list(tmp_path.iterdir())
