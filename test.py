import argparse
import csv
import json
import os
import time

import numpy as np
import torch
from tqdm import tqdm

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


def evaluate_model(env, node_embeddings, cfg, k_seeds, candidate_multiplier, hybrid_weight, device):
    agent = PPOAgent(cfg.embedding_dim, env.n_nodes, device, cfg)
    ppo_path = os.path.join(cfg.save_dir, f"ppo_agent_k{k_seeds}.pth")
    agent.load(ppo_path)

    env.update_candidate_seeds(k_seeds, multiplier=candidate_multiplier)

    t0 = time.perf_counter()
    seed_set = select_seeds(env, node_embeddings, agent, k_seeds, hybrid_weight=hybrid_weight)
    selection_sec = time.perf_counter() - t0

    mc_rng = np.random.default_rng(cfg.seed + 5000 + k_seeds)
    spreads = []
    for _ in tqdm(range(cfg.test_runs), desc=f"Testing k={k_seeds} (MC={cfg.test_mc_iterations})"):
        spreads.append(
            env.simulate_influence(seed_set, mc_iterations=cfg.test_mc_iterations, rng=mc_rng)
        )

    final_influence = float(np.mean(spreads))
    std_influence = float(np.std(spreads))
    coverage = final_influence / env.n_nodes * 100.0 if env.n_nodes else 0.0

    print("\n" + "=" * 52)
    print(f"Evaluation complete | k={k_seeds} (c={candidate_multiplier}, omega={hybrid_weight:.2f})")
    print(f"Selected seed nodes: {sorted(seed_set)}")
    print(f"Expected influence ({cfg.test_runs}x{cfg.test_mc_iterations} MC): {final_influence:.2f} +/- {std_influence:.2f}")
    print(f"Network coverage: {coverage:.2f}% | Online selection: {selection_sec:.4f}s")
    print("=" * 52)

    dataset_name = os.path.basename(cfg.data_path)
    results_file = os.path.join(cfg.results_dir, "test_results.csv")
    file_exists = os.path.isfile(results_file)
    with open(results_file, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(
                [
                    "Dataset",
                    "k_seeds",
                    "Candidate_Multiplier",
                    "Hybrid_Weight",
                    "Best_Seeds",
                    "Final_Influence",
                    "Std_Influence",
                    "Coverage_Percent",
                    "Selection_Time_Sec",
                    "MC_Runs",
                    "MC_Iterations",
                    "Timestamp",
                ]
            )
        writer.writerow(
            [
                dataset_name,
                k_seeds,
                candidate_multiplier,
                f"{hybrid_weight:.2f}",
                str(sorted(seed_set)),
                f"{final_influence:.4f}",
                f"{std_influence:.4f}",
                f"{coverage:.2f}",
                f"{selection_sec:.4f}",
                cfg.test_runs,
                cfg.test_mc_iterations,
                time.strftime("%Y-%m-%d %H:%M:%S"),
            ]
        )

    seeds_path = os.path.join(cfg.results_dir, f"seeds_k{k_seeds}.txt")
    with open(seeds_path, "w", encoding="utf-8") as f:
        f.write(f"# Dataset: {dataset_name}\n")
        f.write(f"# Budget k: {k_seeds}\n")
        f.write(f"# Candidate multiplier c: {candidate_multiplier}\n")
        f.write(f"# Hybrid weight omega: {hybrid_weight:.2f}\n")
        f.write(f"# Expected influence: {final_influence:.4f} +/- {std_influence:.4f}\n")
        f.write(f"# Coverage: {coverage:.2f}%\n")
        f.write(f"# Online selection time (s): {selection_sec:.4f}\n")
        f.write(f"{sorted(seed_set)}\n")


def parse_args():
    cfg = Config()
    parser = argparse.ArgumentParser(description="Evaluate trained HRL-GAT models under WIC Monte Carlo simulation.")
    parser.add_argument("--data-path", default="data/test_dataset.csv", help="Path to test dataset edge-list CSV file.")
    parser.add_argument("--save-dir", default=cfg.save_dir, help="Directory containing checkpoints.")
    parser.add_argument("--results-dir", default=cfg.results_dir, help="Directory to save test results.")
    parser.add_argument(
        "--k-values",
        nargs="+",
        type=int,
        default=cfg.k_values,
        help="Seed budgets to evaluate.",
    )
    parser.add_argument(
        "--candidate-multiplier",
        type=int,
        default=cfg.candidate_multiplier,
        help="ECMR candidate pool multiplier c.",
    )
    parser.add_argument(
        "--hybrid-weight",
        type=float,
        default=0.0,
        help="Inference heuristic weight omega (0.0 = pure PPO policy).",
    )
    parser.add_argument(
        "--use-val-config",
        action="store_true",
        help="Load per-k (c, omega) selected in results/best_validation_config.json.",
    )
    parser.add_argument("--runs", type=int, default=cfg.test_runs, help="Number of independent evaluation batches.")
    parser.add_argument(
        "--mc-iterations",
        type=int,
        default=cfg.test_mc_iterations,
        help="Monte Carlo simulations per batch (default: 5000).",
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
        candidate_multiplier=args.candidate_multiplier,
        test_runs=args.runs,
        test_mc_iterations=args.mc_iterations,
    )
    device = setup_device(cfg.device)
    set_seed(cfg.seed)
    ensure_dir(cfg.results_dir)

    val_configs = {}
    if args.use_val_config:
        val_cfg_path = os.path.join(cfg.results_dir, "best_validation_config.json")
        if os.path.exists(val_cfg_path):
            with open(val_cfg_path, "r", encoding="utf-8") as f:
                val_configs = json.load(f)
            print(f"Loaded validation config from: {val_cfg_path}")
        else:
            print(f"Warning: {val_cfg_path} not found; falling back to CLI defaults.")

    processor = GraphDataProcessor(cfg.data_path, device)
    G, features, edge_index = processor.load_and_process()
    node_embeddings = load_pretrained_gat(cfg, features, edge_index, device)
    env = InfluenceEnvironment(G, features, seed=cfg.seed)

    for k in cfg.k_values:
        print(f"\n{'=' * 28} Testing HRL-GAT (k={k}) {'=' * 28}")
        selected_cfg = val_configs.get(str(k), {})
        c_mult = selected_cfg.get("candidate_multiplier", args.candidate_multiplier)
        omega = selected_cfg.get("hybrid_weight", args.hybrid_weight)
        evaluate_model(env, node_embeddings, cfg, k, c_mult, omega, device)


if __name__ == "__main__":
    main()
