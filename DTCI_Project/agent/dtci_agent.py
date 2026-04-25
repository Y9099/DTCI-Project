# agent/dtci_agent.py
import torch
import torch.nn as nn
import torch.optim as optim
from agent.ppo_micro import MicroPPONetwork
from types_def import MicroState, MicroAction
from config import CONFIG


class RolloutBuffer:
    def __init__(self):
        self.states = []
        self.actions_alpha = []
        self.actions_mig = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []

    def clear(self):
        self.states.clear()
        self.actions_alpha.clear()
        self.actions_mig.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.values.clear()
        self.dones.clear()


class DTCIAgent:
    def __init__(self):
        self.network = MicroPPONetwork()
        self.optimizer = optim.Adam(self.network.parameters(), lr=3e-4)
        self.buffer = RolloutBuffer()

        self.alpha_min = CONFIG.get("alpha_min", 0.1)
        self.V = CONFIG["num_vehicles"]
        self.gamma = 0.99
        self.lam = 0.95
        self.clip_ratio = 0.2
        self.ppo_epochs = 4

    def generate_safe_mask(self, state: MicroState) -> torch.Tensor:
        batch_size = state.kv_cache_size.shape[0]
        mask = torch.ones((batch_size, self.V))
        backhaul_cap = CONFIG.get("backhaul_capacity", 1000)

        for b in range(batch_size):
            total_kv = torch.sum(state.kv_cache_size[b])
            if total_kv > backhaul_cap:
                max_idx = torch.argmax(state.kv_cache_size[b])
                mask[b, max_idx] = 0.0
        return mask

    @torch.no_grad()
    def select_action_with_mask(self, state: MicroState):
        alpha_dist, mig_dist, state_value = self.network(state)

        alpha_raw = alpha_dist.sample()
        alpha_safe = torch.clamp(alpha_raw, min=self.alpha_min, max=1.0)

        x_mig_raw = mig_dist.sample()
        mask = self.generate_safe_mask(state)
        x_mig_safe = x_mig_raw * mask

        log_prob_alpha = alpha_dist.log_prob(alpha_safe).sum(dim=-1)
        log_prob_mig = mig_dist.log_prob(x_mig_safe).sum(dim=-1)
        total_log_prob = log_prob_alpha + log_prob_mig

        action = MicroAction(alpha_vision=alpha_safe, x_mig=x_mig_safe)
        return action, total_log_prob.detach(), state_value.detach()

    def store_transition(self, state: MicroState, action: MicroAction, reward: torch.Tensor, log_prob: torch.Tensor,
                         value: torch.Tensor, done: bool):
        self.buffer.states.append(state)
        self.buffer.actions_alpha.append(action.alpha_vision)
        self.buffer.actions_mig.append(action.x_mig)
        self.buffer.log_probs.append(log_prob)

        # ====== 切断在 [-50, 50] 之间 ======
        system_reward = reward.sum(dim=1, keepdim=True) * 0.01
        system_reward = torch.clamp(system_reward, min=-50.0, max=50.0)

        self.buffer.rewards.append(system_reward)
        self.buffer.values.append(value)
        self.buffer.dones.append(done)

    def _batch_states(self, state_list) -> MicroState:
        return MicroState(
            sinr=torch.cat([s.sinr for s in state_list], dim=0).detach(),
            dist=torch.cat([s.dist for s in state_list], dim=0).detach(),
            kv_cache_size=torch.cat([s.kv_cache_size for s in state_list], dim=0).detach(),
            vision_raw_size=torch.cat([s.vision_raw_size for s in state_list], dim=0).detach(),
            rem_gpu=torch.cat([s.rem_gpu for s in state_list], dim=0).detach(),
            rem_mem=torch.cat([s.rem_mem for s in state_list], dim=0).detach(),
            rem_time=torch.cat([s.rem_time for s in state_list], dim=0).detach()
        )

    def update(self):
        old_states = self._batch_states(self.buffer.states)
        old_alphas = torch.cat(self.buffer.actions_alpha, dim=0).detach()
        old_migs = torch.cat(self.buffer.actions_mig, dim=0).detach()
        old_log_probs = torch.cat(self.buffer.log_probs, dim=0).detach()
        rewards = torch.cat(self.buffer.rewards, dim=0).detach()
        values = torch.cat(self.buffer.values, dim=0).detach()
        dones = torch.tensor(self.buffer.dones, dtype=torch.float32).unsqueeze(1)

        returns = []
        advantages = []
        gae = 0
        for i in reversed(range(len(rewards))):
            next_value = 0 if i == len(rewards) - 1 else values[i + 1]
            non_terminal = 1.0 - dones[i]

            delta = rewards[i] + self.gamma * next_value * non_terminal - values[i]
            gae = delta + self.gamma * self.lam * non_terminal * gae

            advantages.insert(0, gae)
            returns.insert(0, gae + values[i])

        advantages = torch.stack(advantages).squeeze(1).detach()
        returns = torch.stack(returns).squeeze(1).detach()

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        for _ in range(self.ppo_epochs):
            alpha_dist, mig_dist, new_values = self.network(old_states)

            new_log_prob_alpha = alpha_dist.log_prob(old_alphas).sum(dim=-1)
            new_log_prob_mig = mig_dist.log_prob(old_migs).sum(dim=-1)
            new_log_probs = new_log_prob_alpha + new_log_prob_mig

            # ====== 防爆点 4：钳制新旧策略的概率比，彻底消灭 inf 溢出 ======
            log_ratio = torch.clamp(new_log_probs - old_log_probs, min=-20.0, max=10.0)
            ratios = torch.exp(log_ratio)

            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * advantages
            actor_loss = -torch.min(surr1, surr2).mean()

            critic_loss = nn.MSELoss()(new_values.squeeze(), returns)

            total_loss = actor_loss + 0.5 * critic_loss

            self.optimizer.zero_grad()
            total_loss.backward()


            nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=0.5)

            self.optimizer.step()

        self.buffer.clear()