import pytest
import torch
from torch import nn

from structure_approximation.IntrinsicNN import IntrinsicNN


@pytest.mark.parametrize(('kwargs', 'expected_decay'), [
    pytest.param({}, 0.01, id='legacy-default'),
    pytest.param({'weight_decay': 0.01}, 0.01, id='explicit-default'),
    pytest.param({'weight_decay': 0.0}, 0.0, id='disabled'),
    pytest.param({'weight_decay': 0.05}, 0.05, id='custom'),
])
def test_intrinsic_nn_applies_adamw_weight_decay(kwargs, expected_decay):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    features = torch.tensor([[-1.0, 0.0], [0.0, 1.0], [1.0, 2.0]], dtype=torch.float32, device=device)
    targets = 1.0 + 0.5 * features.sum(dim=1)
    trainer = IntrinsicNN(features, targets, latent_len=2, epochs=1, plot_convergence=False, **kwargs)

    # These parameters predict the targets exactly, isolating weight decay from the loss gradient.
    for parameter in trainer.model.parameters():
        nn.init.constant_(parameter, 0.5)

    trainer.train()

    assert trainer.loss == 0.0
    for parameter in trainer.model.parameters():
        expected = torch.full_like(parameter, 0.5 * (1 - 0.01 * expected_decay))
        torch.testing.assert_close(parameter, expected)
