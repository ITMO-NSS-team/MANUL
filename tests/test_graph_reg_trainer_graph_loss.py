import numpy as np
import pytest
import torch
from torch import nn

from regularizator.GraphRegTrainer import GraphRegTrainer


@pytest.fixture
def graph_trainer():
    def build(weights, base_indices, features=None):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if features is None:
            features = np.arange(6, dtype=float)[:, None]
        model = nn.Linear(1, 1, bias=False, dtype=torch.float64, device=device)
        nn.init.ones_(model.weight)
        return GraphRegTrainer(
            train_features=features, train_target=features[:, 0],
            weights_matrix=weights, base_indices=base_indices,
            model=model, criterion=nn.MSELoss(), optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
            num_epochs=1, batch_size=2, device=device,
        )

    return build


@pytest.mark.parametrize('order', [[0, 1, 2, 3], [3, 0, 2, 1]])
def test_graph_loss_matches_landmark_ids_in_partially_overlapping_batch(graph_trainer, order):
    weights = np.array([
        [0.0, 1.1, 0.2, 1.3],
        [1.1, 0.0, 0.5, 0.4],
        [0.2, 0.5, 0.0, 0.8],
        [1.3, 0.4, 0.8, 0.0],
    ])
    base_indices = np.array([0, 2, 3, 4])
    trainer = graph_trainer(weights[np.ix_(order, order)], base_indices[order])
    predictions = torch.tensor([-1.0, 8.0, 4.0, 2.0], device=trainer.device, dtype=torch.float64, requires_grad=True)

    loss = trainer._compute_graph_loss_global(predictions, batch_indices=np.array([3, 1, 4, 0]))

    a03, a04, a34 = np.exp(-np.square([0.2, 1.3, 0.8]))
    expected_loss = (9 * a03 + 4 * a04 + 25 * a34) / 9
    expected_gradient = predictions.new_tensor([
        -3 * a03 - 5 * a34, 0, 2 * a04 + 5 * a34, 3 * a03 - 2 * a04,
    ]) * (2 / 9)
    torch.testing.assert_close(loss, predictions.new_tensor(expected_loss))
    loss.backward()
    torch.testing.assert_close(predictions.grad, expected_gradient)


def test_graph_loss_ignores_non_finite_distances_and_keeps_real_zero_distances(graph_trainer):
    weights = np.array([
        [0.0, np.nan, 0.0, np.inf],
        [np.nan, 0.0, -np.inf, 1.5],
        [0.0, -np.inf, 0.0, np.nan],
        [np.inf, 1.5, np.nan, 0.0],
    ])
    trainer = graph_trainer(weights, np.arange(len(weights)))
    predictions = torch.tensor(
        [[1.0, 2.0], [2.0, 0.0], [3.0, 1.0], [4.0, 0.0]],
        dtype=torch.float64, device=trainer.device, requires_grad=True,
    )

    loss = trainer._compute_graph_loss_global(predictions)

    affinity = np.exp(-1.5 ** 2)
    torch.testing.assert_close(loss, predictions.new_tensor((5 + 4 * affinity) / 16))
    loss.backward()
    expected = predictions.new_tensor([[-2, 1], [-2 * affinity, 0], [2, -1], [2 * affinity, 0]]) / 8
    torch.testing.assert_close(predictions.grad, expected)


@pytest.mark.parametrize('batch_indices', [[0, 1], [0, 3]], ids=['no-landmarks', 'one-landmark'])
def test_graph_loss_with_at_most_one_landmark_is_a_differentiable_zero(graph_trainer, batch_indices):
    trainer = graph_trainer(np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([3, 4]))
    predictions = torch.tensor([[1.0], [2.0]], device=trainer.device, dtype=torch.float64, requires_grad=True)

    loss = trainer._compute_graph_loss_global(predictions, batch_indices=np.array(batch_indices))

    torch.testing.assert_close(loss, predictions.new_zeros(()))
    loss.backward()
    torch.testing.assert_close(predictions.grad, torch.zeros_like(predictions))


def test_graph_loss_updates_model_when_supervised_gradient_is_zero(graph_trainer):
    trainer = graph_trainer(
        np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([0, 1]), features=np.array([[0.0], [2.0]]),
    )

    trainer.train()

    assert trainer.convergence_history['model_loss'] == [0.0]
    expected_weight = trainer.model.weight.new_full((1, 1), 1 - 0.2 * np.exp(-1))
    torch.testing.assert_close(trainer.model.weight, expected_weight)
