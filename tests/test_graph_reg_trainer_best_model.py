import numpy as np
import pytest
import torch
from torch import nn

from regularizator.GraphRegTrainer import GraphRegTrainer


def make_trainer(validation_losses=None, cache_folder=None):
    features = np.array([[0.0], [2.0]])
    targets = features[:, 0]
    model = nn.Linear(1, 1, bias=False, dtype=torch.float64)
    nn.init.zeros_(model.weight)
    validation_predictions = []
    scheduled_losses = iter(validation_losses or [])

    def criterion(prediction, target):
        if torch.is_grad_enabled():
            return nn.functional.mse_loss(prediction, target)
        validation_predictions.append(prediction.clone())
        return prediction.new_tensor(next(scheduled_losses))

    trainer = GraphRegTrainer(
        train_features=features, train_target=targets,
        weights_matrix=np.array([[0.0, 1.0], [1.0, 0.0]]), base_indices=np.array([0, 1]),
        model=model, criterion=criterion, optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
        val_features=features if validation_losses is not None else None,
        val_targets=targets if validation_losses is not None else None,
        num_epochs=3, batch_size=2, device='cpu', cache_folder=cache_folder,
    )
    return trainer, validation_predictions


@pytest.mark.parametrize('patience', [2, None], ids=['with-early-stopping', 'without-early-stopping'])
def test_best_model_remains_at_lowest_validation_loss(patience):
    trainer, predictions = make_trainer([9.0, 1.0, 4.0])
    trainer.train(early_stopping_patience=patience)

    assert trainer.convergence_history['val_loss'] == [9.0, 1.0, 4.0]
    assert not torch.equal(predictions[1], predictions[2])
    assert trainer.best_epoch == 2
    features = torch.as_tensor(trainer.val_features)
    torch.testing.assert_close(trainer.best_model(features), predictions[1])
    torch.testing.assert_close(trainer.model(features), predictions[2])
    assert trainer.best_model is not trainer.model
    assert not trainer.best_model.training

    with torch.no_grad():
        trainer.model.weight.add_(1.0)
    torch.testing.assert_close(trainer.best_model(features), predictions[1])


def test_training_without_validation_leaves_best_model_unset():
    trainer, _ = make_trainer()
    assert trainer.train() is trainer
    assert trainer.best_model is None
    assert trainer.best_epoch == 0


def test_non_finite_validation_losses_do_not_select_a_best_model(tmp_path):
    trainer, _ = make_trainer([float('inf'), float('nan'), -float('inf')], cache_folder=tmp_path)
    trainer.train(plot_convergence=True)

    assert trainer.best_model is None
    assert trainer.best_epoch == 0
    assert (tmp_path / 'Train_Validation_Convergence.png').is_file()
