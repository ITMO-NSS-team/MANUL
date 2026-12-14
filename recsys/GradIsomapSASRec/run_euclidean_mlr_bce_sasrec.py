"""Train Euclidean MLR with the sampled BCE protocol of the distance heads.

Example:
    python run_euclidean_mlr_bce_sasrec.py --max-users 300 --max-items 800 --seed 1
"""

import os

import torch

from run_euclidean_distance_sasrec import HERE, build_parser, run_experiment
from run_euclidean_mlr_sasrec import EuclideanMLRSASRec


class EuclideanMLRBCESASRec(EuclideanMLRSASRec):
    """The original Euclidean MLR logits, trained with sampled BCE."""

    geometry = "euclidean_mlr_bce"

    def __init__(self, config, item_num):
        # Match the trainable per-item offsets of the original MLR experiment.
        config["bias"] = True
        super().__init__(config, item_num)

    def score(self, features, item_ids):
        """Evaluate only requested items, preserving the original MLR formula."""
        weight = self.item_emb(item_ids)
        w_norm = weight.norm(dim=-1)
        w_unit = weight / w_norm.clamp_min(1e-8).unsqueeze(-1)
        return 4.0 * w_norm * (
            (features * w_unit).sum(dim=-1) - self.scaler[item_ids]
        )

    def forward(self, log_seqs, pos_seqs, neg_seqs):
        features = self.log2feats(log_seqs)
        return self.score(features, pos_seqs), self.score(features, neg_seqs)

    @torch.no_grad()
    def output_geometry(self):
        """Export item vectors without padding, matching the original MLR NPZ."""
        return self.item_emb.weight[:-1].cpu().numpy()

    def distance(self, query, items):
        """Euclidean distance between item vectors for geometry analysis."""
        return torch.linalg.vector_norm(query - items, dim=-1)


if __name__ == "__main__":
    parser = build_parser()
    parser.description = __doc__
    args = parser.parse_args()
    if args.history_path is None:
        args.history_path = os.path.join(
            HERE,
            "euclidean_mlr_bce_sasrec_results",
            f"euclidean_mlr_bce_sasrec_history_{args.max_users}x{args.max_items}_seed{args.seed}.json",
        )
    run_experiment(args, model_class=EuclideanMLRBCESASRec)
