"""Train SASRec with a learnable Poincare distance output head.

The SASRec encoder stays Euclidean. Query and output item vectors are learned
in tangent coordinates, mapped into a fixed-curvature Poincare ball, and scored
with negative geodesic distance. Uses the same training code as the Euclidean
distance experiment.
"""

import torch

from run_euclidean_distance_sasrec import (
    EuclideanDistanceSASRec, build_parser, run_experiment,
)


class PoincareDistanceSASRec(EuclideanDistanceSASRec):
    geometry = "poincare"

    def __init__(self, config, item_num):
        super().__init__(config, item_num)
        self.curvature = float(config["curvature"])

    def map_points(self, points):
        c = self.curvature
        sqrt_c = c ** 0.5
        norm = torch.linalg.vector_norm(points, dim=-1, keepdim=True).clamp_min(1e-8)
        mapped = torch.tanh(sqrt_c * norm) * points / (sqrt_c * norm)
        # Keep denominators positive even when float32 tanh rounds to one.
        radius = (1.0 - 1e-5) / sqrt_c
        return mapped * (radius / torch.linalg.vector_norm(mapped, dim=-1, keepdim=True).clamp_min(1e-8)).clamp(max=1.0)

    def distance(self, query, items):
        c = self.curvature
        delta = torch.linalg.vector_norm(query - items, dim=-1)
        query_denom = (1.0 - c * query.square().sum(dim=-1)).clamp_min(1e-7)
        item_denom = (1.0 - c * items.square().sum(dim=-1)).clamp_min(1e-7)
        return (2.0 / c ** 0.5) * torch.asinh(
            (c ** 0.5) * delta / torch.sqrt(query_denom * item_denom)
        )


if __name__ == "__main__":
    parser = build_parser()
    parser.add_argument("--curvature", type=float, required=True,
                        help="Fixed positive Poincare curvature for this dataset/sample")
    run_experiment(parser.parse_args(), PoincareDistanceSASRec)
