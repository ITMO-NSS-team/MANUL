import copy

import pytest
import torch

from Adam.GradientIsomap import GradientIsomap


FINITE = (1.0, -2.0, 0.5, -0.25, 3.0, 0.0)
PARTIAL = (float('nan'), float('inf'), -float('inf'), -0.25, 3.0, 0.0)
CLEANED = (0.0, 0.0, 0.0, -0.25, 3.0, 0.0)
NON_FINITE = PARTIAL[:3] * 2


@pytest.mark.parametrize(('gradients', 'expected_gradients'), [
    pytest.param([FINITE], [FINITE], id='finite'),
    pytest.param([FINITE, PARTIAL], [FINITE, CLEANED], id='partially-non-finite'),
    pytest.param([NON_FINITE], [None], id='skip-without-optimizer-state'),
    pytest.param([FINITE, NON_FINITE, FINITE], [FINITE, None, FINITE], id='skip-and-resume'),
])
def test_gradient_isomap_guards_adamw_updates(tmp_path, monkeypatch, gradients, expected_gradients):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    features = torch.tensor([[0.0, 0.0], [1.0, 0.3], [0.7, 1.5], [2.3, 0.8]], device=device)
    targets = torch.tensor([0.0, 0.5, 0.2, 1.0], device=device)
    adamw = torch.optim.AdamW
    outer_optimizer = None
    steps = []

    def make_optimizer(params, **kwargs):
        nonlocal outer_optimizer
        optimizer = adamw(params, **kwargs)
        if outer_optimizer is None:
            # GradientIsomap creates the outer optimizer before the inner task models.
            outer_optimizer = optimizer
            parameter, = optimizer.param_groups[0]['params']
            reference = torch.nn.Parameter(parameter.detach().clone())
            reference_optimizer = adamw([reference], **kwargs)
            injected = iter(gradients)
            parameter.register_hook(lambda grad: grad.new_tensor(next(injected)))

            def check_step(optimizer, _args, _kwargs):
                expected = expected_gradients[len(steps)]
                if expected is None:
                    assert parameter.grad is None
                    reference.grad = None
                else:
                    reference.grad = reference.new_tensor(expected)
                    torch.testing.assert_close(parameter.grad, reference.grad, rtol=0, atol=0)

                reference_optimizer.param_groups[0]['lr'] = optimizer.param_groups[0]['lr']
                reference_optimizer.step()
                torch.testing.assert_close(parameter, reference, rtol=0, atol=0)
                torch.testing.assert_close(
                    optimizer.state.get(parameter, {}), reference_optimizer.state.get(reference, {}),
                    rtol=0, atol=0,
                )
                steps.append(expected)

            optimizer.register_step_post_hook(check_step)
        return optimizer

    monkeypatch.setattr(torch.optim, 'AdamW', make_optimizer)
    monkeypatch.setattr('Adam.GradientIsomap.create_visualization', lambda *args: None)
    with torch.random.fork_rng():
        torch.manual_seed(7)
        trainer = GradientIsomap(
            features, targets, latent_len=2, n_neighbors=3, epochs=len(gradients),
            plot_convergence=False, logs_folder=tmp_path, stop_criteria_value=-1.0,
        )
        trainer.train(use_init_assumption=True)

    assert steps == expected_gradients
