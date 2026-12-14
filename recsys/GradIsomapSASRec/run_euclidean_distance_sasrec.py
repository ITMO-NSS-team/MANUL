"""Train SASRec with a learnable Euclidean distance output head.

Run from any directory, for example:
    python run_euclidean_distance_sasrec.py --max-users 300 --max-items 800
The Poincare variant imports this file so both experiments share the same
encoder, data split, negative samples, loss, and evaluation.
"""

import argparse
import copy
import json
import os
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from run_classic_sasrec2 import SASRec, TestDataset, TrainDataset, load_amazon_data


HERE = os.path.dirname(os.path.abspath(__file__))


class EuclideanDistanceSASRec(SASRec):
    """Euclidean SASRec encoder, projected query, separate output item table."""

    geometry = "euclidean"

    def __init__(self, config, item_num):
        super().__init__(config, item_num)
        if "curvature" in config:
            self.curvature = float(config["curvature"])
        dim = config["head_dim"]
        self.query_projection = nn.Linear(config["hidden_units"], dim)
        self.output_item_emb = nn.Embedding(item_num + 1, dim, padding_idx=item_num)
        nn.init.xavier_uniform_(self.output_item_emb.weight[:-1])
        with torch.no_grad():
            self.output_item_emb.weight[-1].zero_()
        # A shared affine calibration lets a negative distance serve as a BCE logit.
        self.log_distance_scale = nn.Parameter(torch.zeros(()))
        self.score_bias = nn.Parameter(torch.zeros(()))

    def map_points(self, points):
        return points

    def distance(self, query, items):
        return torch.linalg.vector_norm(query - items, dim=-1)

    def score(self, features, item_ids):
        query = self.map_points(self.query_projection(features))
        items = self.map_points(self.output_item_emb(item_ids))
        distance = self.distance(query, items)
        return self.score_bias - self.log_distance_scale.exp() * distance

    def forward(self, log_seqs, pos_seqs, neg_seqs):
        features = self.log2feats(log_seqs)
        return self.score(features, pos_seqs), self.score(features, neg_seqs)

    @torch.no_grad()
    def output_geometry(self):
        return self.map_points(self.output_item_emb.weight[:-1]).cpu().numpy()


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-users", type=int, default=6000)
    parser.add_argument("--max-items", type=int, default=3000)
    parser.add_argument("--min-seq-len", type=int, default=5)
    parser.add_argument("--dataset-dir-name", default="amazon_beauty")
    parser.add_argument("--dataset-type", choices=("amazon", "movielens"), default="amazon")
    parser.add_argument("--category", default="Beauty_and_Personal_Care")
    parser.add_argument("--hidden-units", type=int, default=64)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--maxlen", type=int, default=50)
    parser.add_argument("--num-blocks", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=1)
    parser.add_argument("--dropout-rate", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--num-neg", type=int, default=99)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--history-path", default=None)
    parser.add_argument("--geometry-path", default=None,
                        help="Optional NPZ with output item coordinates and pairwise distances")
    parser.add_argument("--device", default=None, help="Default: CUDA if available, otherwise CPU")
    return parser


def evaluate(model, loader, device, criterion, top_k=10):
    model.eval()
    losses, hits, ndcgs = [], [], []
    with torch.no_grad():
        for seq, candidates, labels in loader:
            seq, candidates, labels = seq.to(device), candidates.to(device), labels.to(device)
            scores = model.score(model.log2feats(seq)[:, -1, :].unsqueeze(1), candidates)
            losses.append(criterion(scores, labels).item())
            rank = (scores[:, 1:] > scores[:, :1]).sum(dim=1)
            hits.extend((rank < top_k).float().cpu().tolist())
            ndcgs.extend(torch.where(rank < top_k,
                                     1.0 / torch.log2(rank.float() + 2.0),
                                     torch.zeros_like(rank, dtype=torch.float)).cpu().tolist())
    return {"loss": float(np.mean(losses)), "hr@10": float(np.mean(hits)),
            "ndcg@10": float(np.mean(ndcgs))}


def run_experiment(args, model_class=EuclideanDistanceSASRec):
    if args.max_items < 2 or args.max_users < 1 or args.head_dim < 1:
        raise ValueError("max-items >= 2, max-users >= 1, and head-dim >= 1 are required")
    if args.hidden_units < 1 or args.num_heads < 1 or args.maxlen < 1 or args.batch_size < 1:
        raise ValueError("hidden-units, num-heads, maxlen, and batch-size must be positive")
    if args.epochs < 1 or args.patience < 1 or args.num_neg < 1:
        raise ValueError("epochs, patience, and num-neg must be positive")
    if args.hidden_units % args.num_heads:
        raise ValueError("hidden-units must be divisible by num-heads")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    config = {
        "hidden_units": args.hidden_units, "head_dim": args.head_dim,
        "maxlen": args.maxlen, "num_blocks": args.num_blocks,
        "num_heads": args.num_heads, "dropout_rate": args.dropout_rate,
        "learning_rate": args.learning_rate, "batch_size": args.batch_size,
        "epochs": args.epochs, "patience": args.patience,
    }
    if hasattr(args, "curvature"):
        if not np.isfinite(args.curvature) or args.curvature <= 0:
            raise ValueError("curvature must be a positive finite number")
        config["curvature"] = args.curvature
    train_seqs, val_targets, test_targets, num_users, num_items, user_pos_set = load_amazon_data(
        args.dataset_dir_name, args.category, args.max_users, args.max_items,
        args.min_seq_len, args.dataset_type
    )
    if not train_seqs or not val_targets or not test_targets:
        raise ValueError("No train/validation/test sequences; increase the dataset limits")
    train = TrainDataset(train_seqs, num_items, args.maxlen)
    val = TestDataset(train_seqs, val_targets, num_items, args.maxlen, user_pos_set, args.num_neg)
    test_seqs = {u: seq + [val_targets[u]] for u, seq in train_seqs.items() if u in val_targets}
    test = TestDataset(test_seqs, test_targets, num_items, args.maxlen, user_pos_set, args.num_neg)
    if not len(train) or not len(val) or not len(test):
        raise ValueError("Empty dataset after sequence filtering")
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val, batch_size=32)
    test_loader = DataLoader(test, batch_size=32)

    model = model_class(config, num_items).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, betas=(0.9, 0.98))
    criterion = nn.BCEWithLogitsLoss()
    history_path = args.history_path or os.path.join(HERE, f"{model.geometry}_distance_sasrec_history.json")
    os.makedirs(os.path.dirname(os.path.abspath(history_path)), exist_ok=True)
    history = {"geometry": model.geometry, "config": config, "seed": args.seed,
               "dataset_type": args.dataset_type, "dataset_dir_name": args.dataset_dir_name,
               "device": str(device), "num_users": int(num_users), "num_items": int(num_items),
               "num_neg": args.num_neg, "epochs": [], "best_epoch": None,
               "best_val_hr": None, "test_hr": None, "test_ndcg": None}
    if hasattr(model, "curvature"):
        history["curvature"] = model.curvature
    best_hr, best_state, stale = -1.0, None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for seq, pos, neg in train_loader:
            seq, pos, neg = seq.to(device), pos.to(device), neg.to(device)
            pos_scores, neg_scores = model(seq, pos, neg)
            valid = pos != num_items
            loss = criterion(pos_scores[valid], torch.ones_like(pos_scores[valid]))
            loss += criterion(neg_scores[valid], torch.zeros_like(neg_scores[valid]))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        metrics = evaluate(model, val_loader, device, criterion)
        print(f"Epoch {epoch:02d} | Train Loss {np.mean(losses):.4f} | "
              f"Val Loss {metrics['loss']:.4f} | HR@10 {metrics['hr@10']:.4f} | "
              f"NDCG@10 {metrics['ndcg@10']:.4f}", flush=True)
        history["epochs"].append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                                  "val_loss": metrics["loss"],
                                  "val_hr@10": metrics["hr@10"],
                                  "val_ndcg@10": metrics["ndcg@10"]})
        if metrics["hr@10"] > best_hr:
            best_hr, best_state, stale = metrics["hr@10"], copy.deepcopy(model.state_dict()), 0
            history["best_epoch"] = epoch
            history["best_val_hr"] = best_hr
        else:
            stale += 1
        with open(history_path, "w", encoding="utf-8") as file:
            json.dump(history, file, ensure_ascii=False, indent=2)
        if stale >= args.patience:
            print(f"Early stopping at epoch {epoch}")
            break
    if best_state is None:
        raise ValueError("At least one training epoch is required")
    model.load_state_dict(best_state)
    test_metrics = evaluate(model, test_loader, device, criterion)
    history["test_hr"] = test_metrics["hr@10"]
    history["test_ndcg"] = test_metrics["ndcg@10"]
    with open(history_path, "w", encoding="utf-8") as file:
        json.dump(history, file, ensure_ascii=False, indent=2)
    if args.geometry_path:
        z = model.output_geometry()
        distances = np.empty((len(z), len(z)), dtype=np.float32)
        with torch.no_grad():
            points = torch.from_numpy(z).to(device)
            for start in range(0, len(z), 64):
                distances[start:start + 64] = model.distance(
                    points[start:start + 64, None, :], points[None, :, :]
                ).cpu().numpy()
        os.makedirs(os.path.dirname(os.path.abspath(args.geometry_path)), exist_ok=True)
        np.savez(args.geometry_path, Z=z, D=distances, best_val_hr=best_hr,
                 test_hr=test_metrics["hr@10"], test_ndcg=test_metrics["ndcg@10"])
        print(f"Saved geometry: {args.geometry_path}")
    print(f"{model.geometry} | Best Val HR@10 {best_hr:.4f} | "
          f"Test HR@10 {test_metrics['hr@10']:.4f} | Test NDCG@10 {test_metrics['ndcg@10']:.4f}")
    print(f"Saved history: {history_path}")
    return history


if __name__ == "__main__":
    run_experiment(build_parser().parse_args())
