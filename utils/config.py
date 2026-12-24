from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Config:
    # Path configuration
    data_path: str = "data/train_dataset.csv"
    save_dir: str = "checkpoints"
    results_dir: str = "results"

    # Reproducibility & device
    seed: int = 42
    device: Optional[str] = None

    # GAT pretraining configuration
    embedding_dim: int = 64
    hidden_dim: int = 128
    gat_heads: int = 8
    gat_epochs: int = 500
    gat_lr: float = 1e-3
    lambda_smooth: float = 0.1

    # RL / PPO configuration
    k_values: List[int] = field(default_factory=lambda: list(range(5, 51, 5)))
    candidate_multiplier: int = 6
    rl_epochs: int = 50
    batch_size: int = 64
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    max_grad_norm: float = 0.5
    temperature: float = 0.5
    heuristic_weight: float = 0.4
    ppo_epochs: int = 4
    entropy_coef: float = 0.01
    value_coef: float = 0.5

    # Simulation counts for train / validate / test
    train_mc_iterations: int = 10
    val_every: int = 10
    val_runs: int = 5
    val_mc_iterations: int = 500
    test_runs: int = 1
    test_mc_iterations: int = 5000
