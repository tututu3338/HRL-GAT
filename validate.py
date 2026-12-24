import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from models.gat import GATEncoder
from rl.agent import PPOAgent
from rl.env import InfluenceEnvironment
from train import select_seeds
from utils.config import Config
from utils.data_loader import GraphDataProcessor
from utils.misc import ensure_dir, set_seed, setup_device


def load_pretrained_gat(cfg, features, edge_index, device):
    gat_path = os.path.join(cfg.save_dir, "gat_pretrained.pth")
    if not os.path.exists(gat_path):
        raise FileNotFoundError(
            f"Pretrained GAT checkpoint not found: {gat_path}. Run train.py first."
        )
    gat = GATEncoder(
        in_dim=features.shape[1],
        hidden_dim=cfg.hidden_dim,
        out_dim=cfg.embedding_dim,
        device=device,
        heads=cfg.gat_heads,
    )
    try:
        state = torch.load(gat_path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(gat_path, map_location=device)
    gat.load_state_dict(state)
    gat.eval()
    with torch.no_grad():
        return gat(features, edge_index)


def parse_args():
    cfg = Config()
    parser = argparse.ArgumentParser(description="Validate HRL-GAT checkpoints and inference hyperparameters.")
    parser.add_argument("--data-path", default="data/val_dataset.csv", help="Path to validation dataset edge-list CSV file.")
    parser.add_argument("--save-dir", default=cfg.save_dir, help="Directory containing checkpoints.")
    parser.add_argument("--results-dir", default=cfg.results_dir, help="Directory to store validation outputs.")
    parser.add_argument(
        "--k-values",
        nargs="+",
        type=int,
        default=cfg.k_values,
        help="Seed budgets to validate.",
    )
    parser.add_argument(
        "--candidate-multipliers",
        nargs="+",
        type=int,
        default=[cfg.candidate_multiplier],
        help="Candidate pool multipliers c to compare.",
    )
    parser.add_argument(
        "--hybrid-weights",
        nargs="+",
        type=float,
        default=[0.0, 0.2, 0.4],
        help="Inference heuristic weights omega to compare (0.0 = pure PPO policy).",
    )
    parser.add_argument("--val-runs", type=int, default=cfg.val_runs, help="Number of validation repetitions.")
    parser.add_argument(
        "--val-mc",
        type=int,
        default=cfg.val_mc_iterations,
        help="WIC MC simulations per validation repetition.",
    )
    parser.add_argument("--seed", type=int, default=cfg.seed, help="Random seed.")
    parser.add_argument("--device", default=cfg.device, help="Device override (cpu or cuda).")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = Config(
        data_path=args.data_path,
        save_dir=args.save_dir,
        results_dir=args.results_dir,
        seed=args.seed,
        device=args.device,
        k_values=args.k_values,
        val_runs=args.val_runs,
        val_mc_iterations=args.val_mc,
    )
    device = setup_device(cfg.device)
    set_seed(cfg.seed)
    ensure_dir(cfg.results_dir)

    processor = GraphDataProcessor(cfg.data_path, device)
    G, features, edge_index = processor.load_and_process()
    node_embeddings = load_pretrained_gat(cfg, features, edge_index, device)
    env = InfluenceEnvironment(G, features, seed=cfg.seed)

    dataset_name = os.path.basename(cfg.data_path)
    val_csv = os.path.join(cfg.results_dir, "validation_results.csv")
    best_cfg_path = os.path.join(cfg.results_dir, "best_validation_config.json")
    rows = []
    best_configs = {}

    for k in cfg.k_values:
        print(f"\n{'=' * 26} Validating HRL-GAT (k={k}) {'=' * 26}")
        agent = PPOAgent(cfg.embedding_dim, G.number_of_nodes(), device, cfg)
        ppo_path = os.path.join(cfg.save_dir, f"ppo_agent_k{k}.pth")
        agent.load(ppo_path)

        best_entry = None
        for c_mult in args.candidate_multipliers:
            env.update_candidate_seeds(k, multiplier=c_mult)
            for omega in args.hybrid_weights:
                t0 = time.perf_counter()
                seeds = select_seeds(env, node_embeddings, agent, k, hybrid_weight=omega)
                select_sec = time.perf_counter() - t0

                run_rng = np.random.default_rng(cfg.seed + 2000 + k)
                scores = [
                    env.simulate_influence(seeds, mc_iterations=cfg.val_mc_iterations, rng=run_rng)
                    for _ in range(cfg.val_runs)
                ]
                mean_spread = float(np.mean(scores))
                std_spread = float(np.std(scores))
                coverage = mean_spread / env.n_nodes * 100.0 if env.n_nodes else 0.0

                entry = {
                    "Dataset": dataset_name,
                    "k_seeds": k,
                    "Candidate_Multiplier": c_mult,
                    "Hybrid_Weight": f"{omega:.2f}",
                    "Val_Mean_Spread": f"{mean_spread:.4f}",
                    "Val_Std_Spread": f"{std_spread:.4f}",
                    "Coverage_Percent": f"{coverage:.2f}",
                    "Selection_Time_Sec": f"{select_sec:.4f}",
                    "Seeds": str(sorted(seeds)),
                    "Timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                rows.append(entry)
                print(
                    f"  c={c_mult}, omega={omega:.2f} | "
                    f"val={mean_spread:.2f} +/- {std_spread:.2f} | "
                    f"cov={coverage:.2f}% | sel={select_sec:.4f}s"
                )

                if best_entry is None or mean_spread > best_entry["mean_spread"]:
                    best_entry = {
                        "mean_spread": mean_spread,
                        "std_spread": std_spread,
                        "candidate_multiplier": c_mult,
                        "hybrid_weight": omega,
                        "seeds": sorted(seeds),
                    }

        best_configs[str(k)] = best_entry
        print(
            f"  -> Best for k={k}: c={best_entry['candidate_multiplier']}, "
            f"omega={best_entry['hybrid_weight']:.2f} "
            f"(val={best_entry['mean_spread']:.2f} +/- {best_entry['std_spread']:.2f})"
        )

    fieldnames = [
        "Dataset",
        "k_seeds",
        "Candidate_Multiplier",
        "Hybrid_Weight",
        "Val_Mean_Spread",
        "Val_Std_Spread",
        "Coverage_Percent",
        "Selection_Time_Sec",
        "Seeds",
        "Timestamp",
    ]
    with open(val_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with open(best_cfg_path, "w", encoding="utf-8") as f:
        json.dump(best_configs, f, indent=2)

    print(f"\nValidation results saved to: {val_csv}")
    print(f"Best validation config saved to: {best_cfg_path}")


if __name__ == "__main__":
    main()
