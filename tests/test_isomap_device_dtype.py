import pytest
import torch

from Adam.Isomap import IsomapNN


@pytest.fixture(params=[
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
])
def device(request):
    return request.param


def example_distances(dtype, device):
    points = torch.tensor([
        [0.0, 0.1, 0.2],
        [1.0, 0.3, 0.1],
        [0.2, 1.3, 0.4],
        [1.3, 1.4, 0.7],
        [1.4, 2.0, 0.1],
        [2.2, 1.1, 0.9],
    ], dtype=dtype, device=device)
    new_points = points.new_tensor([[0.8, 1.1, 0.3], [1.8, 0.5, 0.6]])
    return torch.cdist(points, points), torch.cdist(new_points, points)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_isomap_forward_transform_and_backward_keep_device_and_dtype(device, dtype):
    distances, test_distances = example_distances(dtype, device)
    test_distances.requires_grad_()
    model = IsomapNN(distances, n_components=2, n_neighbors=4)

    embedding = model()
    projected = model.transform(test_distances)
    assert embedding.shape == (6, 2)
    assert projected.shape == (2, 2)
    for result in (embedding, projected, model.distances_matrix, model.dist_matrix_):
        assert result.device == distances.device
        assert result.dtype == dtype
        assert torch.isfinite(result).all()

    (embedding.square().sum() + projected.square().sum()).backward()
    for gradient in (model.layer.grad, test_distances.grad):
        assert gradient.device == distances.device
        assert gradient.dtype == dtype
        assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0

    simple = model._compute_test_shortest_paths(test_distances, optimized=False)
    optimized = model._compute_test_shortest_paths(test_distances)
    torch.testing.assert_close(simple, optimized)
    assert model._double_centering(distances).dtype == dtype


@torch.no_grad()
def test_fitted_isomap_can_move_before_transform(device):
    distances, test_distances = example_distances(torch.float32, "cpu")
    model = IsomapNN(distances, n_components=2, n_neighbors=4)
    model.fit_transform(distances)
    before = model.transform(test_distances)

    model.to(device=device, dtype=torch.float64)
    after = model.transform(test_distances)

    expected_device = model.layer.device
    assert model.params_inds_in_matrix.device == expected_device
    assert model.params_inds_in_matrix.dtype == torch.long
    assert model.distances_matrix.device == expected_device
    assert after.device == expected_device and after.dtype == torch.float64
    torch.testing.assert_close(after.to(before), before, atol=1e-6, rtol=1e-6)
    assert model().dtype == torch.float64


def test_isomap_strictly_loads_legacy_state_dict():
    distances, _ = example_distances(torch.float64, "cpu")
    rows, cols = torch.triu_indices(distances.size(0), distances.size(1), offset=1)
    legacy_state = {"layer": distances[rows, cols] * 1.25}
    model = IsomapNN(distances, n_components=2, n_neighbors=4)

    model.load_state_dict(legacy_state, strict=True)
    model()

    assert set(model.state_dict()) == {"layer"}
    torch.testing.assert_close(model.distances_matrix, distances * 1.25)
