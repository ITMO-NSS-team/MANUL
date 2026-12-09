import torch
from torch import nn
from Adam.KernelPCA import KernelPCA


def smacof_single_pytorch(
    dissimilarities,
    n_components=2,
    init=None,
    max_iter=300,
    eps=1e-3,
    random_state=None,
    device='cpu',
    verbose=0
):
    D = dissimilarities.to(device).double()  # Force double precision
    n_samples = D.shape[0]

    if random_state is not None:
        torch.manual_seed(random_state)

    # Initialize and scale X to match D's magnitude
    if init is None:
        X = torch.rand(n_samples, n_components, device=device, dtype=torch.double)
        with torch.no_grad():
            S_init = torch.cdist(X, X, p=2)
            scale = (D.mean() / S_init.mean()).item()
            X *= scale
    else:
        X = init.to(device).double()

    old_stress = None
    for it in range(max_iter):
        S = torch.cdist(X, X, p=2) + 1e-6  # Add epsilon to avoid division by zero
        stress = 0.5 * torch.sum((S - D)**2)

        # Guttman transform
        ratio = D / S
        B = -ratio
        diag_updates = ratio.sum(dim=1)
        B.diagonal().add_(diag_updates)

        X_new = (1.0 / n_samples) * (B @ X)

        # Update X and compute normalization
        X = X_new
        dis = torch.norm(X, dim=1).sum()
        if dis < 1e-6:
            dis = D.new_tensor(1e-6)

        normalized_stress = stress / dis
        if verbose >= 2:
            print(f"Iter {it}: Stress = {stress.item()}")

        # Check convergence
        if old_stress is not None and (old_stress - normalized_stress) < eps:
            if verbose:
                print(f"Converged at iteration {it}")
            break
        old_stress = normalized_stress

    return X


class FloydWarshall(torch.autograd.Function):
    """Shortest paths for nonnegative edge weights and a fixed zero diagonal.

    Infinite weights denote missing edges. When two paths have equal length,
    the first path found is kept, including a direct edge if it ties.
    """

    @staticmethod
    def forward(ctx, graph):
        n_samples = graph.size(0)
        dist = graph.clone()
        vertices = torch.arange(n_samples, device=graph.device)
        next_hop = vertices.unsqueeze(0).expand(n_samples, n_samples)

        for k in range(n_samples):
            via_k = dist[:, k:k + 1] + dist[k:k + 1, :]
            next_hop = torch.where(via_k < dist, next_hop[:, k:k + 1], next_hop)
            dist = torch.minimum(dist, via_k)

        ctx.save_for_backward(next_hop, dist.isfinite())
        return dist

    @staticmethod
    def backward(ctx, grad_output):
        next_hop, reachable = ctx.saved_tensors
        n_samples = next_hop.size(0)
        vertices = torch.arange(n_samples, device=next_hop.device)
        target = vertices.unsqueeze(0).expand_as(next_hop)
        current = vertices.unsqueeze(1).expand_as(next_hop)
        active = reachable & (current != target)
        grad_edges = grad_output.new_zeros(n_samples * n_samples)

        # Each active pair contributes its upstream gradient to every edge on its path.
        for _ in range(n_samples - 1):
            if not active.any():
                break
            following = next_hop[current, target]
            edges = (current * n_samples + following)[active]
            grad_edges.scatter_add_(0, edges, grad_output[active])
            current = following
            active = active & (current != target)

        return grad_edges.view_as(next_hop)


class TestPointShortestPaths(torch.autograd.Function):
    @staticmethod
    def forward(ctx, test_dist, dist_matrix, n_neighbors):
        """
        Forward pass to compute shortest paths for test points to training points.
        """
        n_test, n_train = test_dist.size()

        neighbors = torch.topk(test_dist, n_neighbors, largest=False).indices  # Shape: (n_test, n_neighbors)

        neighbor_distances = test_dist.gather(1, neighbors)  # Shape: (n_test, n_neighbors)
        dist_matrix_neighbors = dist_matrix[neighbors]  # Shape: (n_test, n_neighbors, n_train)

        combined_distances = dist_matrix_neighbors + neighbor_distances.unsqueeze(-1)  # Shape: (n_test, n_neighbors, n_train)

        G_X, min_indices = combined_distances.min(dim=1)  # G_X: (n_test, n_train), min_indices: (n_test, n_train)

        ctx.save_for_backward(test_dist, dist_matrix, neighbors, min_indices)
        ctx.n_neighbors = n_neighbors

        return G_X

    @staticmethod
    def backward(ctx, grad_output):
        """
        Backward pass to compute gradients for test_dist and dist_matrix.
        """
        test_dist, dist_matrix, neighbors, min_indices = ctx.saved_tensors
        n_neighbors = ctx.n_neighbors
        n_test, n_train = test_dist.size()

        grad_test_dist = torch.zeros_like(test_dist)
        grad_dist_matrix = torch.zeros_like(dist_matrix)

        for i in range(n_test):
            neighbor_indices = neighbors[i]  # Shape: (n_neighbors,)
            min_idx = min_indices[i]  # Shape: (n_train,)

            for j in range(n_train):
                neighbor = neighbor_indices[min_idx[j]]
                grad_test_dist[i, neighbor] += grad_output[i, j]
                grad_dist_matrix[neighbor, j] += grad_output[i, j]

        return grad_test_dist, grad_dist_matrix, None


class IsomapNN(nn.Module):
    def __init__(self, weights_initial_assumption: torch.tensor,
                 n_components: int = 2,
                 n_neighbors: int = 25,
                 eigval_choice: str = 'MDS'):
        super().__init__()
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.register_buffer('distances_matrix', weights_initial_assumption, persistent=False)
        self.register_buffer('dist_matrix_', None, persistent=False)
        self.register_buffer('embedding_', None, persistent=False)
        self.register_buffer('refined_embedding_', None, persistent=False)
        self._init_weights(weights_initial_assumption)
        self.kernel_pca_ = KernelPCA(n_components=self.n_components,eigval_choice=eigval_choice)

    def update_distance_matrix(self):
        matrix = self.layer.new_zeros(self.distances_matrix.shape)
        rows, cols = self.params_inds_in_matrix.unbind(dim=1)
        weights = self.layer.abs()
        matrix[rows, cols] = weights
        matrix[cols, rows] = weights
        self.distances_matrix = matrix

    def _init_weights(self, distances_matrix):
        upper_diag = torch.triu(distances_matrix, diagonal=1)
        params_inds = torch.nonzero(upper_diag)
        self.register_buffer('params_inds_in_matrix', params_inds, persistent=False)
        values = upper_diag[params_inds[:, 0], params_inds[:, 1]]
        self.layer = torch.nn.Parameter(values)

    def _compute_shortest_paths_simple(self, graph):
        """Compute shortest paths using Floyd-Warshall algorithm."""
        n_samples = graph.size(0)
        dist = graph.clone()
        for k in range(n_samples):
            dist = torch.minimum(dist, dist[:, k:k+1] + dist[k:k+1, :])
        return dist



    def _compute_shortest_paths_optimized(self, graph):
        """
        Wrapper for memory-efficient shortest path computation.
        """
        return FloydWarshall.apply(graph)

    def _compute_shortest_paths(self, graph, optimized=True):
        """Compute shortest paths using Floyd-Warshall algorithm."""
        if optimized:
            dist = self._compute_shortest_paths_optimized(graph)
        else:
            dist = self._compute_shortest_paths_simple(graph)
        return dist

    def _compute_test_shortest_paths_simple(self, test_distances):
        n_test = test_distances.size(0)
        n_train = self.dist_matrix_.size(0)
        G_X = test_distances.new_full((n_test, n_train), float('inf'))
        for i in range(n_test):
            distances = test_distances[i]
            neighbors = torch.topk(distances, self.n_neighbors, largest=False).indices
            for neighbor in neighbors:
                G_X[i] = torch.minimum(G_X[i], self.dist_matrix_[neighbor] + distances[neighbor])
        return G_X

    def _compute_test_shortest_paths_optimized(self, test_distances):
        """
        Wrapper for memory-efficient test shortest path computation.
        """
        return TestPointShortestPaths.apply(test_distances, self.dist_matrix_, self.n_neighbors)

    def _compute_test_shortest_paths(self,test_distances,optimized=True):
        '''Compute shortest paths for test points to training points'''
        if optimized:
            dist = self._compute_test_shortest_paths_optimized(test_distances)
        else:
            dist = self._compute_test_shortest_paths_simple(test_distances)
        return dist

    def _construct_graph(self, distance_matrix):
        """Construct a graph where only the distances to neighbors are preserved."""
        n_samples = distance_matrix.size(0)
        graph = torch.full_like(distance_matrix, float('inf'))
        for i in range(n_samples):
            distances = distance_matrix[i]
            neighbors = torch.topk(distances, self.n_neighbors, largest=False).indices
            graph[i, neighbors] = distances[neighbors]
        graph = torch.min(graph, graph.T)  # Ensure symmetry
        return graph

    def _double_centering(self, distances):
        """Perform double centering on the distance matrix."""
        n_samples = distances.size(0)
        H = torch.eye(n_samples, device=distances.device, dtype=distances.dtype) - 1 / n_samples
        K = -0.5 * H @ (distances ** 2) @ H
        return K

    def fit_transform(self, distance_matrix, SMACOF_refine = False):
        """Fit the model and return the embedding for the training set."""
        graph = self._construct_graph(distance_matrix)
        geodesic_distances = self._compute_shortest_paths(graph)

        geodesic_distances = torch.nan_to_num(geodesic_distances, nan=0.0, posinf=0.0, neginf=0.0)

        # Add small epsilon to avoid completely zero distances
        geodesic_distances = geodesic_distances + 1e-8

        self.dist_matrix_ = geodesic_distances.clone()

        G = self.dist_matrix_**2
        G *= -0.5

        G_reg = G + torch.eye(G.size(0), device=G.device, dtype=G.dtype) * 1e-6

        self.embedding_ = self.kernel_pca_.fit_transform(G_reg)

        if SMACOF_refine:
            self.refined_embedding_ = smacof_single_pytorch(self.distances_matrix, n_components=self.n_components,init=self.embedding_,device=G.device)
            return self.refined_embedding_
        else:
            return self.embedding_

    def transform(self, test_distances,SMACOF_refine = False):
        if self.dist_matrix_ is None:
            raise ValueError('Fit IsomapNN before calling transform.')
        test_distances = test_distances.to(self.dist_matrix_)
        G_X = self._compute_test_shortest_paths(test_distances,optimized=True)

        if SMACOF_refine:
            diss = G_X.clone()

        # Center the distances for test points
        train_mean = torch.mean(self.dist_matrix_ ** 2, dim=1, keepdim=True)
        overall_mean = torch.mean(self.dist_matrix_ ** 2)
        G_X **= 2
        G_X *= -0.5


        if SMACOF_refine:
            self.refined_embedding_ = smacof_single_pytorch(diss, n_components=self.n_components,init=self.kernel_pca_.transform(G_X),device=G_X.device)
            return self.refined_embedding_
        else:
            return self.kernel_pca_.transform(G_X)

    def forward(self):
        self.update_distance_matrix()
        transformed_points = self.fit_transform(self.distances_matrix)
        return transformed_points
