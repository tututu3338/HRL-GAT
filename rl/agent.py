import os
import torch
import torch.nn.functional as F

from models.policy import ActorNetwork, CriticNetwork


class PPOAgent:
    """Clipped PPO agent with GAE and redundancy-aware composite features.

    Composite action feature:
        f_i^(t) = [z_i || z_bar_St || delta_i^(t) || psi_i]
    where delta_i^(t) = 1 - max_{v in S_t} cos_sim(z_i, z_v) (1 when S_0 is empty)
    and psi_i = [degree_norm, clustering_coef, ecmr_norm].
    """

    def __init__(self, embedding_dim, n_nodes, device, cfg):
        self.device = device
        self.n_nodes = n_nodes
        self.embedding_dim = embedding_dim

        self.action_feature_dim = 2 * embedding_dim + 4
        self.state_dim = embedding_dim

        self.actor = ActorNetwork(self.action_feature_dim, hidden_dim=cfg.hidden_dim).to(device)
        self.critic = CriticNetwork(self.state_dim, hidden_dim=cfg.hidden_dim).to(device)

        self.optimizer = torch.optim.Adam(
            [
                {"params": self.actor.parameters()},
                {"params": self.critic.parameters()},
            ],
            lr=cfg.lr,
        )

        self.clip_ratio = cfg.clip_ratio
        self.max_grad_norm = cfg.max_grad_norm
        self.temperature = cfg.temperature
        self.gamma = cfg.gamma
        self.gae_lambda = cfg.gae_lambda
        self.entropy_coef = getattr(cfg, "entropy_coef", 0.01)
        self.value_coef = getattr(cfg, "value_coef", 0.5)
        self.ppo_epochs = getattr(cfg, "ppo_epochs", 4)

    def build_composite_features(self, node_embeddings, valid_nodes, seed_set, env):
        valid_nodes_t = torch.tensor(valid_nodes, dtype=torch.long, device=self.device)
        z_i = node_embeddings[valid_nodes_t]
        n_valid = len(valid_nodes)

        if seed_set:
            seed_indices = torch.tensor(seed_set, dtype=torch.long, device=self.device)
            seed_embeddings = node_embeddings[seed_indices]
            z_bar = seed_embeddings.mean(dim=0, keepdim=True).expand(n_valid, -1)

            z_i_norm = F.normalize(z_i, dim=1)
            seed_norm = F.normalize(seed_embeddings, dim=1)
            max_sim = torch.mm(z_i_norm, seed_norm.t()).max(dim=1)[0]
            delta_i = (1.0 - max_sim).unsqueeze(1)
        else:
            z_bar = torch.zeros(n_valid, self.embedding_dim, device=self.device)
            delta_i = torch.ones(n_valid, 1, device=self.device)

        psi_list = [env.get_structural_features(node) for node in valid_nodes]
        psi_i = torch.tensor(psi_list, dtype=torch.float32, device=self.device)

        return torch.cat([z_i, z_bar, delta_i, psi_i], dim=1)

    def get_state_repr(self, node_embeddings, seed_set):
        if seed_set:
            seed_indices = torch.tensor(seed_set, dtype=torch.long, device=self.device)
            return node_embeddings[seed_indices].mean(dim=0)
        return torch.zeros(self.embedding_dim, device=self.device)

    def get_action(self, node_embeddings, valid_nodes, seed_set, env, deterministic=False):
        if not valid_nodes:
            return None, None, None

        was_training = self.actor.training
        if deterministic:
            self.actor.eval()
        try:
            with torch.no_grad():
                composite_features = self.build_composite_features(
                    node_embeddings, valid_nodes, seed_set, env
                )
                scores = self.actor(composite_features) / self.temperature
                probs = F.softmax(scores, dim=0)

                if not torch.isfinite(probs).all():
                    return None, None, None

                dist = torch.distributions.Categorical(probs)
                action_idx = torch.argmax(probs) if deterministic else dist.sample()
                log_prob = dist.log_prob(action_idx)
                selected_node = valid_nodes[action_idx.item()]
                return selected_node, log_prob, action_idx
        finally:
            if deterministic:
                self.actor.train(was_training)

    def compute_gae(self, values, rewards):
        advantages = torch.zeros_like(rewards)
        last_gae = 0.0
        for t in reversed(range(len(rewards))):
            next_value = values[t + 1] if t < len(rewards) - 1 else 0.0
            delta = rewards[t] + self.gamma * next_value - values[t]
            last_gae = delta + self.gamma * self.gae_lambda * last_gae
            advantages[t] = last_gae
        returns = advantages + values
        return advantages, returns

    def update(self, trajectory):
        if len(trajectory) < 2:
            return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

        rewards = torch.tensor(
            [t["reward"] for t in trajectory], dtype=torch.float32, device=self.device
        )
        old_log_probs = torch.tensor(
            [t["old_log_prob"] for t in trajectory], dtype=torch.float32, device=self.device
        )
        state_reprs = torch.stack([t["state_repr"] for t in trajectory])

        with torch.no_grad():
            values = self.critic(state_reprs).squeeze(-1)
            advantages, returns = self.compute_gae(values, rewards)
            if len(advantages) > 1:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        n_steps = len(trajectory)

        for _ in range(self.ppo_epochs):
            epoch_policy_loss = torch.tensor(0.0, device=self.device)
            epoch_value_loss = torch.tensor(0.0, device=self.device)
            epoch_entropy = torch.tensor(0.0, device=self.device)

            for t, step_data in enumerate(trajectory):
                candidate_features = step_data["candidate_features"]
                action_idx = step_data["action_idx"]
                if not isinstance(action_idx, torch.Tensor):
                    action_idx = torch.tensor(action_idx, device=self.device)

                scores = self.actor(candidate_features) / self.temperature
                probs = F.softmax(scores, dim=0)
                dist = torch.distributions.Categorical(probs)

                new_log_prob = dist.log_prob(action_idx)
                entropy = dist.entropy()

                ratio = torch.exp(new_log_prob - old_log_probs[t])
                surr1 = ratio * advantages[t]
                surr2 = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * advantages[t]
                policy_loss = -torch.min(surr1, surr2)

                value_pred = self.critic(state_reprs[t].unsqueeze(0)).squeeze()
                value_loss = F.mse_loss(value_pred, returns[t])

                epoch_policy_loss = epoch_policy_loss + policy_loss
                epoch_value_loss = epoch_value_loss + value_loss
                epoch_entropy = epoch_entropy + entropy

            loss = (
                epoch_policy_loss / n_steps
                + self.value_coef * epoch_value_loss / n_steps
                - self.entropy_coef * epoch_entropy / n_steps
            )

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()

            total_policy_loss += epoch_policy_loss.item() / n_steps
            total_value_loss += epoch_value_loss.item() / n_steps
            total_entropy += epoch_entropy.item() / n_steps

        return {
            "policy_loss": total_policy_loss / self.ppo_epochs,
            "value_loss": total_value_loss / self.ppo_epochs,
            "entropy": total_entropy / self.ppo_epochs,
        }

    def save(self, path):
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
            },
            path,
        )

    def load(self, path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found: {path}")
        try:
            checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        except TypeError:
            checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        print(f"PPO model loaded: {path}")
