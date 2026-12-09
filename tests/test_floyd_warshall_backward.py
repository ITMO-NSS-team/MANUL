import pytest
import torch

from Adam.Isomap import FloydWarshall, IsomapNN


@pytest.fixture(params=[
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
])
def device(request):
    return request.param


def test_forward_and_backward_follow_shortest_paths(device):
    inf = float("inf")
    graph = torch.tensor([
        [0, 2, 8, inf],
        [inf, 0, 3, inf],
        [inf, inf, 0, 4],
        [inf, inf, inf, 0],
    ], dtype=torch.float64, device=device, requires_grad=True)

    distances = FloydWarshall.apply(graph)
    torch.testing.assert_close(distances, graph.new_tensor([
        [0, 2, 5, 9],
        [inf, 0, 3, 7],
        [inf, inf, 0, 4],
        [inf, inf, inf, 0],
    ]))

    grad_distances = torch.zeros_like(distances)
    grad_distances[0, 2] = -2
    grad_distances[0, 3] = 5
    grad_distances[1, 3] = -1
    grad_graph, = torch.autograd.grad(distances, graph, grad_outputs=grad_distances)

    expected = torch.zeros_like(graph)
    expected[0, 1] = 3
    expected[1, 2] = 2
    expected[2, 3] = 4
    torch.testing.assert_close(grad_graph, expected)


def test_unreachable_pairs_and_diagonal_have_zero_gradient(device):
    inf = float("inf")
    graph = torch.tensor([
        [0, 1, inf],
        [1, 0, inf],
        [inf, inf, 0],
    ], dtype=torch.float64, device=device, requires_grad=True)

    distances = FloydWarshall.apply(graph)
    torch.testing.assert_close(distances, graph)
    grad_graph, = torch.autograd.grad(distances, graph, grad_outputs=torch.ones_like(distances))

    torch.testing.assert_close(grad_graph, graph.new_tensor([
        [0, 1, 0],
        [1, 0, 0],
        [0, 0, 0],
    ]))


@pytest.mark.parametrize("direct_distance", [2.0, float("inf")], ids=["direct-path", "first-intermediate"])
def test_equal_length_alternatives_keep_the_first_path(device, direct_distance):
    inf = float("inf")
    graph = torch.tensor([
        [0, 0, 1, direct_distance],
        [inf, 0, inf, 2],
        [inf, inf, 0, 1],
        [inf, inf, inf, 0],
    ], dtype=torch.float64, device=device, requires_grad=True)

    distance = FloydWarshall.apply(graph)[0, 3]
    grad_graph, = torch.autograd.grad(distance, graph)

    torch.testing.assert_close(distance, graph.new_tensor(2.0))
    expected = torch.zeros_like(graph)
    if direct_distance == 2.0:
        expected[0, 3] = 1
    else:
        expected[0, 1] = 1
        expected[1, 3] = 1
    torch.testing.assert_close(grad_graph, expected)


def test_isomap_shortest_paths_pass_gradcheck_for_symmetric_parameters(device):
    size = 4
    rows, cols = torch.triu_indices(size, size, offset=1, device=device)
    parameters = torch.tensor([1, 5, 9, 2, 7, 4], dtype=torch.float64, device=device, requires_grad=True)

    def distance_matrix(weights):
        upper = weights.new_zeros((size, size))
        upper[rows, cols] = weights
        return upper + upper.T

    isomap = IsomapNN(distance_matrix(parameters.detach()), n_neighbors=size)

    def shortest_paths(weights):
        return isomap._compute_shortest_paths(distance_matrix(weights))

    assert torch.autograd.gradcheck(shortest_paths, (parameters,))
