# HRL-GAT

A hybrid reinforcement learning framework combining Graph Attention Networks (GAT), Expected Cascade Multiple Reward (ECMR) candidate screening, and Proximal Policy Optimization (PPO) for Influence Maximization (IM) under the Weighted Independent Cascade (WIC) diffusion model.

## Overview

HRL-GAT solves seed selection in three coordinated stages:

1. **Self-supervised Representation Learning (`models/gat.py`)**: A three-layer residual GAT encoder with batch normalization is pretrained once per network using a contrastive link-prediction objective regularized by WIC-weighted Laplacian smoothing.
2. **Propagation-Guided Candidate Compression (`rl/env.py`)**: ECMR ranks nodes by combining one-hop and two-hop local WIC propagation potential with normalized degree and anti-clustering factors, shrinking the action space to `c * k` candidates.
3. **Redundancy-Aware Sequential Optimization (`rl/agent.py`, `models/policy.py`)**: A clipped PPO agent with Generalized Advantage Estimation (GAE) selects seeds sequentially using composite action features `[z_i || z_bar_St || delta_i^(t) || psi_i]`, where `delta_i^(t)` explicitly measures embedding diversity against the already selected seed set. A decaying heuristic–policy hybrid weight (`omega`) stabilizes exploration during training and can be tuned during validation.

## Repository Structure

```text
HRL-GAT/
├── models/
│   ├── __init__.py
│   ├── gat.py             # Residual GAT encoder and self-supervised pretraining
│   └── policy.py          # Actor and Critic networks
├── rl/
│   ├── __init__.py
│   ├── agent.py           # Clipped PPO agent with GAE and diversity-aware features
│   └── env.py             # WIC diffusion environment, ECMR screening, MC simulator
├── utils/
│   ├── __init__.py
│   ├── config.py          # Default hyperparameters and paths
│   ├── data_loader.py     # Edge-list CSV loader and node feature normalization
│   └── misc.py            # Device selection, seeding, and directory helpers
├── train.py               # Stage 1–3 training pipeline with periodic validation
├── validate.py            # Validation and hyperparameter selection pipeline
├── test.py                # Final WIC Monte Carlo testing pipeline
├── requirements.txt       # Python dependencies
└── README.md
```

## Requirements & Installation

- Python >= 3.9
- PyTorch >= 2.0.0 and PyTorch Geometric >= 2.4.0 (CPU or CUDA)

```bash
pip install -r requirements.txt
```

## Dataset Format

Place graph edge-list CSV files inside `data/` (for example, `data/train_dataset.csv`, `data/val_dataset.csv`, and `data/test_dataset.csv`). Each row specifies an undirected edge between two node IDs (self-loops and duplicate edges are removed automatically, and nodes are relabeled to `0..N-1`; both headered and headerless CSV files are supported):

```csv
source,target
0,1
0,2
1,3
```

## Complete Workflow: Train, Validate, and Test

### 1. Training (`train.py`)

Pretrains the GAT encoder once (saved to `checkpoints/gat_pretrained.pth`), builds the ECMR candidate pool, and trains a PPO policy for each seed budget `k in {5, 10, ..., 50}`. Periodic in-training validation tracks and saves the best checkpoint per budget.

```bash
python train.py --data-path data/train_dataset.csv
```

Optional customization example:

```bash
python train.py \
  --data-path data/train_dataset.csv \
  --k-values 5 10 15 20 25 30 35 40 45 50 \
  --gat-epochs 500 \
  --rl-epochs 50 \
  --candidate-multiplier 6 \
  --heuristic-weight 0.4 \
  --lr 3e-4 \
  --clip-ratio 0.2 \
  --gamma 0.99 \
  --gae-lambda 0.95 \
  --train-mc 10 \
  --val-every 10 \
  --seed 42
```

Use `--retrain-gat` to overwrite an existing `checkpoints/gat_pretrained.pth`.

Outputs:
- `checkpoints/gat_pretrained.pth` — pretrained GAT encoder weights
- `checkpoints/ppo_agent_k{k}.pth` — best PPO Actor-Critic checkpoint for budget `k`
- `results/train_log_k{k}.csv` — per-episode loss, hybrid weight, entropy, and validation spread
- `results/train_summary.csv` — summary of best validation episode, spread, runtime, and selected seeds

### 2. Validation (`validate.py`)

Evaluates saved checkpoints across candidate pool multipliers (`c`) and inference hybrid weights (`omega`), runs repeated WIC Monte Carlo validation, and exports the best per-budget configuration.

```bash
python validate.py \
  --data-path data/val_dataset.csv \
  --candidate-multipliers 2 3 4 5 6 7 8 \
  --hybrid-weights 0.0 0.2 0.4 \
  --val-runs 5 \
  --val-mc 500 \
  --seed 42
```

Outputs:
- `results/validation_results.csv` — validation spread, standard deviation, coverage, and selection time for every `(k, c, omega)` configuration
- `results/best_validation_config.json` — best `(c, omega)` configuration selected for each budget `k`

### 3. Testing (`test.py`)

Loads the pretrained GAT encoder and best PPO checkpoints, selects the final seed set for each budget `k`, measures online selection latency, and evaluates expected influence spread using the WIC Monte Carlo estimator (default `R = 5000` simulations).

Run with the configuration selected by `validate.py`:

```bash
python test.py \
  --data-path data/test_dataset.csv \
  --use-val-config \
  --runs 1 \
  --mc-iterations 5000 \
  --seed 42
```

Or specify parameters directly (e.g., pure deterministic PPO with `omega = 0.0`):

```bash
python test.py \
  --data-path data/test_dataset.csv \
  --k-values 5 10 15 20 25 30 35 40 45 50 \
  --candidate-multiplier 6 \
  --hybrid-weight 0.0 \
  --runs 1 \
  --mc-iterations 5000 \
  --seed 42
```

Outputs:
- `results/test_results.csv` — dataset, budget `k`, selected seeds, expected influence spread, standard deviation, coverage (%), and online selection latency
- `results/seeds_k{k}.txt` — selected seed node list and summary statistics for budget `k`

## Default Hyperparameters

| Parameter | Default | Description |
| :--- | :---: | :--- |
| `embedding_dim` | `64` | Output dimension of GAT node embeddings |
| `hidden_dim` | `128` | Hidden dimension for GAT and Actor-Critic layers |
| `gat_heads` | `8` | Number of multi-head attention heads |
| `gat_epochs` | `500` | Self-supervised GAT pretraining epochs |
| `lambda_smooth` | `0.1` | Weight of WIC-weighted Laplacian smoothing loss |
| `candidate_multiplier` (`c`) | `6` | ECMR candidate pool size multiplier (`|C| = c * k`) |
| `rl_epochs` | `50` | PPO training episodes per seed budget |
| `lr` | `3e-4` | Adam learning rate for Actor and Critic |
| `clip_ratio` (`epsilon`) | `0.2` | PPO surrogate clipping parameter |
| `gamma` | `0.99` | Reward discount factor |
| `gae_lambda` | `0.95` | Generalized Advantage Estimation parameter |
| `temperature` | `0.5` | Action softmax temperature |
| `heuristic_weight` (`omega`) | `0.4` | Initial heuristic guidance weight during training |
| `ppo_epochs` | `4` | PPO update epochs per collected trajectory |
| `entropy_coef` | `0.01` | Entropy bonus coefficient |
| `value_coef` | `0.5` | Value loss coefficient |
| `val_runs` × `val_mc_iterations` | `5 × 500` | Validation Monte Carlo protocol |
| `test_runs` × `test_mc_iterations` | `1 × 5000` | Final testing Monte Carlo protocol |

## Reproducibility

- Fixed seeds (`--seed 42` by default) control Python, NumPy, PyTorch, and CUDA randomness as well as dedicated `numpy.random.default_rng` streams for validation and testing Monte Carlo simulations.
- Pass `--device cpu` or `--device cuda` to any entry-point script to override automatic device detection.
- All outputs are written under `checkpoints/` and `results/`.
