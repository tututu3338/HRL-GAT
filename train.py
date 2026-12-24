import argparse
import csv
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from models.gat import GATEncoder
from rl.agent import PPOAgent
from rl.env import InfluenceEnvironment
from utils.config import Config
from utils.data_loader import GraphDataProcessor
from utils.misc import ensure_dir, set_seed, setup_device


def select_seeds(env, node_embeddings, agent, k_seeds, hybrid_weight=0.0):
    """Select k seeds sequentially using deterministic PPO or hybrid guidance."""
    seed_set = []
    candidate_seeds = env.candidate_seeds
    was_training = agent.actor.training
    agent.actor.eval()

    try:
        for _ in range(k_seeds):
            valid_actions = [node for node in candidate_seeds if node not in seed_set]
            if not valid_actions:
                break

            if hybrid_weight <= 0.0:
                action, _, _ = agent.get_action(
                    node_embeddings, valid_actions, seed_set, env, deterministic=True
                )
                if action is not None:
                    seed_set.append(action)
                continue

            with torch.no_grad():
                composite_features = agent.build_composite_features(
                    node_embeddings, valid_actions, seed_set, env
                )
                policy_scores = agent.actor(composite_features).detach().cpu().numpy()

            heuristic_scores = np.array(
                [env.get_heuristic_score(node, seed_set) for node in valid_actions],
                dtype=np.float64,
            )

            p_span = policy_scores.max() - policy_scores.min()
            p_norm = (
                (policy_scores - policy_scores.min()) / p_span
                if p_span > 1e-12
                else np.zeros_like(policy_scores)
            )

            h_span = heuristic_scores.max() - heuristic_scores.min()
            h_norm = (
                (heuristic_scores - heuristic_scores.min()) / h_span
                if h_span > 1e-12
                else np.zeros_like(heuristic_scores)
            )

            combined = (1.0 - hybrid_weight) * p_norm + hybrid_weight * h_norm
            seed_set.append(valid_actions[int(np.argmax(combined))])
    finally:
        agent.actor.train(was_training)

    return seed_set


def load_or_pretrain_gat(cfg, features, edge_index, device, retrain=False):
    gat = GATEncoder(
        in_dim=features.shape[1],
        hidden_dim=cfg.hidden_dim,
        out_dim=cfg.embedding_dim,
        device=device,
        heads=cfg.gat_heads,
    )
    gat_path = os.path.join(cfg.save_dir, "gat_pretrained.pth")

    if os.path.exists(gat_path) and not retrain:
        try:
            state = torch.load(gat_path, map_location=device, weights_only=True)
        except TypeError:
            state = torch.load(gat_path, map_location=device)
        gat.load_state_dict(state)
        print(f"Loaded pretrained GAT weights: {gat_path}")
    else:
        print("Starting self-supervised GAT pretraining...")
        gat.pretrain(
            features,
            edge_index,
            epochs=cfg.gat_epochs,
            lambda_smooth=cfg.lambda_smooth,
            lr=cfg.gat_lr,
        )
        torch.save(gat.state_dict(), gat_path)
        print(f"Saved pretrained GAT weights: {gat_path}")

    gat.eval()
    with torch.no_grad():
        node_embeddings = gat(features, edge_index)
    return gat, node_embeddings


def train_im_agent(env, agent, node_embeddings, cfg, k_seeds, seed=42):
    """Train PPO agent for budget k with periodic in-training validation."""
    best_seeds = []
    best_influence = -1.0
    best_episode = 0
    best_actor_state = None
    best_critic_state = None
    device = agent.device

    env.update_candidate_seeds(k_seeds, multiplier=cfg.candidate_multiplier)
    candidate_seeds = env.candidate_seeds
    print(f"Using candidate seed pool: {len(candidate_seeds)} nodes (c={cfg.candidate_multiplier})")

    weight_decay = cfg.heuristic_weight / max(cfg.rl_epochs, 1)
    log_rows = []
    val_rng = np.random.default_rng(seed + 1000 + k_seeds)

    for episode in tqdm(range(cfg.rl_epochs), desc=f"Training k={k_seeds}"):
        trajectory = []
        seed_set = []
        current_weight = max(0.0, cfg.heuristic_weight - episode * weight_decay)

        for _ in range(k_seeds):
            valid_actions = [node for node in candidate_seeds if node not in seed_set]
            if not valid_actions:
                break

            state_repr = agent.get_state_repr(node_embeddings, seed_set)
            composite_features = agent.build_composite_features(
                node_embeddings, valid_actions, seed_set, env
            )

            if random.random() < current_weight:
                heuristic_scores = [env.get_heuristic_score(node, seed_set) for node in valid_actions]
                best_idx = int(np.argmax(heuristic_scores))
                action = valid_actions[best_idx]
                action_idx = torch.tensor(best_idx, device=device)

                with torch.no_grad():
                    scores = agent.actor(composite_features) / agent.temperature
                    probs = F.softmax(scores, dim=0)
                    dist = torch.distributions.Categorical(probs)
                    log_prob = dist.log_prob(action_idx)
            else:
                action, log_prob, action_idx = agent.get_action(
                    node_embeddings, valid_actions, seed_set, env
                )
                if action is None:
                    continue

            reward = env.get_reward(seed_set, action, mc_iterations=cfg.train_mc_iterations)
            seed_set.append(action)

            trajectory.append(
                {
                    "candidate_features": composite_features.detach(),
                    "action_idx": action_idx,
                    "old_log_prob": log_prob.item(),
                    "reward": reward,
                    "state_repr": state_repr.detach(),
                }
            )

        loss_info = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
        if len(trajectory) >= 2:
            loss_info = agent.update(trajectory)

        val_mean = None
        if (episode + 1) % max(cfg.val_every, 1) == 0 or (episode + 1) == cfg.rl_epochs:
            eval_seeds = select_seeds(env, node_embeddings, agent, k_seeds, hybrid_weight=0.0)
            eval_scores = [
                env.simulate_influence(eval_seeds, mc_iterations=cfg.train_mc_iterations, rng=val_rng)
                for _ in range(5)
            ]
            val_mean = float(np.mean(eval_scores))
            val_std = float(np.std(eval_scores))

            if val_mean > best_influence:
                best_influence = val_mean
                best_episode = episode + 1
                best_seeds = eval_seeds.copy()
                best_actor_state = {k: v.detach().cpu().clone() for k, v in agent.actor.state_dict().items()}
                best_critic_state = {k: v.detach().cpu().clone() for k, v in agent.critic.state_dict().items()}
                print(
                    f"Episode {episode + 1}/{cfg.rl_epochs} | "
                    f"New best val spread: {best_influence:.2f} +/- {val_std:.2f}"
                )

        log_rows.append(
            {
                "episode": episode + 1,
                "hybrid_weight": f"{current_weight:.4f}",
                "policy_loss": f"{loss_info['policy_loss']:.6f}",
                "value_loss": f"{loss_info['value_loss']:.6f}",
                "entropy": f"{loss_info['entropy']:.6f}",
                "val_spread": f"{val_mean:.4f}" if val_mean is not None else "",
            }
        )

    if best_actor_state is not None and best_critic_state is not None:
        agent.actor.load_state_dict(best_actor_state)
        agent.critic.load_state_dict(best_critic_state)
    else:
        best_seeds = select_seeds(env, node_embeddings, agent, k_seeds, hybrid_weight=0.0)
        best_influence = env.simulate_influence(best_seeds, mc_iterations=cfg.train_mc_iterations, rng=val_rng)
        best_episode = cfg.rl_epochs

    return best_seeds, best_influence, best_episode, log_rows


def save_training_artifacts(cfg, dataset_name, k, best_seeds, best_influence, best_episode, elapsed, log_rows):
    log_path = os.path.join(cfg.results_dir, f"train_log_k{k}.csv")
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["episode", "hybrid_weight", "policy_loss", "value_loss", "entropy", "val_spread"],
        )
        writer.writeheader()
        writer.writerows(log_rows)

    summary_path = os.path.join(cfg.results_dir, "train_summary.csv")
    file_exists = os.path.isfile(summary_path)
    with open(summary_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(
                [
                    "Dataset",
                    "k_seeds",
                    "Best_Episode",
                    "Best_Val_Spread",
                    "Candidate_Multiplier",
                    "Heuristic_Weight",
                    "Training_Time_Sec",
                    "Best_Seeds",
                    "Timestamp",
                ]
            )
        writer.writerow(
            [
                dataset_name,
                k,
                best_episode,
                f"{best_influence:.4f}",
                cfg.candidate_multiplier,
                f"{cfg.heuristic_weight:.4f}",
                f"{elapsed:.2f}",
                str(sorted(best_seeds)),
                time.strftime("%Y-%m-%d %H:%M:%S"),
            ]
        )


def parse_args():
    cfg = Config()
    parser = argparse.ArgumentParser(description="Train HRL-GAT (GAT pretraining + ECMR + PPO).")
    parser.add_argument("--data-path", default=cfg.data_path, help="Path to train dataset edge-list CSV file.")
    parser.add_argument("--save-dir", default=cfg.save_dir, help="Directory for model checkpoints.")
    parser.add_argument("--results-dir", default=cfg.results_dir, help="Directory for training logs.")
    parser.add_argument(
        "--k-values",
        nargs="+",
        type=int,
        default=cfg.k_values,
        help="Seed budgets to train (default: 5 10 ... 50).",
    )
    parser.add_argument("--gat-epochs", type=int, default=cfg.gat_epochs, help="GAT pretraining epochs.")
    parser.add_argument("--lambda-smooth", type=float, default=cfg.lambda_smooth, help="Smoothing loss weight.")
    parser.add_argument("--rl-epochs", type=int, default=cfg.rl_epochs, help="PPO training episodes per budget.")
    parser.add_argument(
        "--candidate-multiplier",
        type=int,
        default=cfg.candidate_multiplier,
        help="ECMR candidate pool multiplier c (|C| = c * k).",
    )
    parser.add_argument(
        "--heuristic-weight",
        type=float,
        default=cfg.heuristic_weight,
        help="Initial heuristic guidance weight omega.",
    )
    parser.add_argument("--lr", type=float, default=cfg.lr, help="PPO learning rate.")
    parser.add_argument("--clip-ratio", type=float, default=cfg.clip_ratio, help="PPO clip epsilon.")
    parser.add_argument("--gamma", type=float, default=cfg.gamma, help="Discount factor.")
    parser.add_argument("--gae-lambda", type=float, default=cfg.gae_lambda, help="GAE lambda.")
    parser.add_argument(
        "--train-mc",
        type=int,
        default=cfg.train_mc_iterations,
        help="WIC MC simulations per training reward step.",
    )
    parser.add_argument("--val-every", type=int, default=cfg.val_every, help="Validation interval (episodes).")
    parser.add_argument("--seed", type=int, default=cfg.seed, help="Random seed.")
    parser.add_argument("--device", default=cfg.device, help="Device override (cpu or cuda).")
    parser.add_argument("--retrain-gat", action="store_true", help="Force GAT pretraining even if checkpoint exists.")
    return parser.parse_args()


def build_config(args):
    return Config(
        data_path=args.data_path,
        save_dir=args.save_dir,
        results_dir=args.results_dir,
        seed=args.seed,
        device=args.device,
        gat_epochs=args.gat_epochs,
        lambda_smooth=args.lambda_smooth,
        k_values=args.k_values,
        candidate_multiplier=args.candidate_multiplier,
        rl_epochs=args.rl_epochs,
        lr=args.lr,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_ratio=args.clip_ratio,
        heuristic_weight=args.heuristic_weight,
        train_mc_iterations=args.train_mc,
        val_every=args.val_every,
    )


def main():
    args = parse_args()
    cfg = build_config(args)
    device = setup_device(cfg.device)
    set_seed(cfg.seed)
    ensure_dir(cfg.save_dir)
    ensure_dir(cfg.results_dir)

    processor = GraphDataProcessor(cfg.data_path, device)
    G, features, edge_index = processor.load_and_process()

    _, node_embeddings = load_or_pretrain_gat(
        cfg, features, edge_index, device, retrain=args.retrain_gat
    )
    env = InfluenceEnvironment(G, features, seed=cfg.seed)

    dataset_name = os.path.basename(cfg.data_path)
    for k in cfg.k_values:
        print(f"\n{'=' * 28} Training HRL-GAT (k={k}) {'=' * 28}")
        set_seed(cfg.seed + k)
        agent = PPOAgent(cfg.embedding_dim, G.number_of_nodes(), device, cfg)

        start_time = time.time()
        best_seeds, best_influence, best_episode, log_rows = train_im_agent(
            env, agent, node_embeddings, cfg, k, seed=cfg.seed
        )
        elapsed = time.time() - start_time

        ckpt_path = os.path.join(cfg.save_dir, f"ppo_agent_k{k}.pth")
        agent.save(ckpt_path)
        save_training_artifacts(
            cfg, dataset_name, k, best_seeds, best_influence, best_episode, elapsed, log_rows
        )
        print(
            f"Saved best checkpoint (episode {best_episode}, val={best_influence:.2f}) -> {ckpt_path} "
            f"[{elapsed:.2f}s]"
        )


if __name__ == "__main__":
    main()
