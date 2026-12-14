"""Train a Euclidean distance head after the same ball map as Poincare SASRec.

Example:
    python run_euclidean_on_ball_sasrec.py --max-users 300 --max-items 800 --curvature 0.0107 --seed 1
"""

from run_euclidean_distance_sasrec import (
    EuclideanDistanceSASRec, build_parser, run_experiment,
)
from run_poincare_distance_sasrec import PoincareDistanceSASRec


class EuclideanOnBallSASRec(EuclideanDistanceSASRec):
    """Keep the Euclidean metric; change only the point mapping."""

    geometry = "euclidean_on_ball"

    def map_points(self, points):
        return PoincareDistanceSASRec.map_points(self, points)


if __name__ == "__main__":
    parser = build_parser()
    parser.add_argument("--curvature", type=float, required=True,
                        help="Same fixed positive curvature as the matching Poincare run")
    run_experiment(parser.parse_args(), EuclideanOnBallSASRec)
