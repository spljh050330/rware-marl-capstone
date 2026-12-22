import csv
import random
from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import rware
from rware.warehouse import RewardType

from ppo_model import ActorCritic
from rware_reward_shaping import PotentialRewardShapingWrapper


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42
ENV_ID = "rware-tiny-2ag-v2"

# Keep the same budget as the original PPO for a controlled first comparison.
TOTAL_TIMESTEPS = 20_000

NUM_STEPS = 128
NUM_EPOCHS = 4
MINIBATCH_SIZE = 128

LEARNING_RATE = 2.5e-4

GAMMA = 0.99
GAE_LAMBDA = 0.95

CLIP_COEF = 0.2
ENT_COEF = 0.01
VF_COEF = 0.5

MAX_GRAD_NORM = 0.5
HIDDEN_DIM = 128
DEVICE = torch.device("cpu")

# Reward-shaping parameters.
SHAPING_ALPHA = 1.0
CARRY_BONUS = 0.25

MODEL_DIR = Path("models")
LOG_DIR = Path("logs")
MODEL_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "ppo_rware_tiny_shaped.pt"
LOG_PATH = LOG_DIR / "ppo_training_shaped.csv"


# ============================================================
# 2. RANDOM SEED
# ============================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(1)


# ============================================================
# 3. ENVIRONMENT
# ============================================================

def make_env():
    base_env = gym.make(
        ENV_ID,
        reward_type=RewardType.GLOBAL,
        normalised_coordinates=True,
        render_mode=None,
    )

    return PotentialRewardShapingWrapper(
        base_env,
        gamma=GAMMA,
        alpha=SHAPING_ALPHA,
        carry_bonus=CARRY_BONUS,
    )


env = make_env()

obs, info = env.reset(seed=SEED)
n_agents = env.unwrapped.n_agents
obs = np.asarray(obs, dtype=np.float32)

if obs.ndim != 2 or obs.shape[0] != n_agents:
    raise ValueError(
        f"Unexpected observation shape: {obs.shape}; agents={n_agents}"
    )

obs_dim = obs.shape[1]
action_dim = env.action_space[0].n

print("========== PPO REWARD-SHAPING CONFIGURATION ==========")
print("Environment:", ENV_ID)
print("Agents:", n_agents)
print("Observation dimension:", obs_dim)
print("Action dimension:", action_dim)
print("Device:", DEVICE)
print("Total environment steps:", TOTAL_TIMESTEPS)
print("Shaping alpha:", SHAPING_ALPHA)
print("Carry bonus:", CARRY_BONUS)
print("======================================================")


# ============================================================
# 4. MODEL AND OPTIMIZER
# ============================================================

agent = ActorCritic(
    obs_dim=obs_dim,
    action_dim=action_dim,
    hidden_dim=HIDDEN_DIM,
).to(DEVICE)

optimizer = optim.Adam(
    agent.parameters(),
    lr=LEARNING_RATE,
    eps=1e-5,
)


# ============================================================
# 5. ROLLOUT BUFFER
# ============================================================

batch_size = NUM_STEPS * n_agents
num_updates = TOTAL_TIMESTEPS // NUM_STEPS

obs_buffer = torch.zeros(
    (NUM_STEPS, n_agents, obs_dim),
    dtype=torch.float32,
    device=DEVICE,
)
actions_buffer = torch.zeros(
    (NUM_STEPS, n_agents),
    dtype=torch.long,
    device=DEVICE,
)
logprobs_buffer = torch.zeros(
    (NUM_STEPS, n_agents),
    dtype=torch.float32,
    device=DEVICE,
)
rewards_buffer = torch.zeros(
    (NUM_STEPS, n_agents),
    dtype=torch.float32,
    device=DEVICE,
)
dones_buffer = torch.zeros(
    NUM_STEPS,
    dtype=torch.float32,
    device=DEVICE,
)
values_buffer = torch.zeros(
    (NUM_STEPS, n_agents),
    dtype=torch.float32,
    device=DEVICE,
)


# ============================================================
# 6. LOGGING
# ============================================================

log_file = open(
    LOG_PATH,
    "w",
    newline="",
    encoding="utf-8",
)
csv_writer = csv.writer(log_file)
csv_writer.writerow([
    "update",
    "environment_steps",
    "avg_episode_shaped_return",
    "avg_episode_base_return",
    "avg_episode_deliveries",
    "avg_episode_shaping_return",
    "mean_potential_after_step",
    "policy_loss",
    "value_loss",
    "entropy",
    "approx_kl",
    "clip_fraction",
])

recent_episodes = deque(maxlen=10)

episode_shaped_return = 0.0
episode_base_return = 0.0
episode_deliveries = 0.0
episode_shaping_return = 0.0
episode_length = 0

global_step = 0


# ============================================================
# 7. PPO TRAINING
# ============================================================

try:
    for update in range(1, num_updates + 1):
        potential_samples = []

        # ----------------------------------------------------
        # 7-1. ROLLOUT COLLECTION
        # ----------------------------------------------------

        for step in range(NUM_STEPS):
            global_step += 1

            obs_tensor = torch.as_tensor(
                obs,
                dtype=torch.float32,
                device=DEVICE,
            )

            with torch.no_grad():
                action, logprob, entropy, value = (
                    agent.get_action_and_value(obs_tensor)
                )

            actions = action.cpu().numpy().tolist()

            next_obs, rewards, terminated, truncated, info = env.step(actions)
            done = bool(terminated or truncated)

            rewards = np.asarray(rewards, dtype=np.float32)
            next_obs = np.asarray(next_obs, dtype=np.float32)

            components = info.get("reward_shaping", {})
            base_team_reward = float(
                components.get("base_team_reward", 0.0)
            )
            shaping_reward = float(
                components.get("shaping_reward", 0.0)
            )
            potential_after = float(
                components.get("potential_after", 0.0)
            )
            potential_samples.append(potential_after)

            obs_buffer[step] = obs_tensor
            actions_buffer[step] = action
            logprobs_buffer[step] = logprob
            rewards_buffer[step] = torch.as_tensor(
                rewards,
                dtype=torch.float32,
                device=DEVICE,
            )
            dones_buffer[step] = float(done)
            values_buffer[step] = value

            shaped_team_reward = float(np.mean(rewards))

            episode_shaped_return += shaped_team_reward
            episode_base_return += base_team_reward
            episode_deliveries += base_team_reward
            episode_shaping_return += shaping_reward
            episode_length += 1

            if done:
                recent_episodes.append({
                    "shaped_return": episode_shaped_return,
                    "base_return": episode_base_return,
                    "deliveries": episode_deliveries,
                    "shaping_return": episode_shaping_return,
                    "length": episode_length,
                })

                print(
                    f"[Episode] step={global_step} "
                    f"length={episode_length} "
                    f"shaped_return={episode_shaped_return:.3f} "
                    f"base_return={episode_base_return:.3f} "
                    f"deliveries={episode_deliveries:.0f} "
                    f"shaping_return={episode_shaping_return:.3f}"
                )

                episode_shaped_return = 0.0
                episode_base_return = 0.0
                episode_deliveries = 0.0
                episode_shaping_return = 0.0
                episode_length = 0

                next_obs, info = env.reset()
                next_obs = np.asarray(next_obs, dtype=np.float32)

            obs = next_obs

        # ----------------------------------------------------
        # 7-2. GAE ADVANTAGE ESTIMATION
        # ----------------------------------------------------

        with torch.no_grad():
            next_obs_tensor = torch.as_tensor(
                obs,
                dtype=torch.float32,
                device=DEVICE,
            )
            _, next_value = agent(next_obs_tensor)

            advantages = torch.zeros_like(rewards_buffer)
            last_gae = torch.zeros(
                n_agents,
                dtype=torch.float32,
                device=DEVICE,
            )

            for t in reversed(range(NUM_STEPS)):
                next_nonterminal = 1.0 - dones_buffer[t]

                if t == NUM_STEPS - 1:
                    next_values = next_value
                else:
                    next_values = values_buffer[t + 1]

                delta = (
                    rewards_buffer[t]
                    + GAMMA * next_values * next_nonterminal
                    - values_buffer[t]
                )

                last_gae = (
                    delta
                    + GAMMA
                    * GAE_LAMBDA
                    * next_nonterminal
                    * last_gae
                )
                advantages[t] = last_gae

            returns = advantages + values_buffer

        # ----------------------------------------------------
        # 7-3. FLATTEN ROLLOUT DATA
        # ----------------------------------------------------

        b_obs = obs_buffer.reshape((-1, obs_dim))
        b_actions = actions_buffer.reshape(-1)
        b_logprobs = logprobs_buffer.reshape(-1)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)

        # ----------------------------------------------------
        # 7-4. PPO UPDATE
        # ----------------------------------------------------

        batch_indices = np.arange(batch_size)

        policy_losses = []
        value_losses = []
        entropies = []
        approx_kls = []
        clip_fractions = []

        for epoch in range(NUM_EPOCHS):
            np.random.shuffle(batch_indices)

            for start in range(0, batch_size, MINIBATCH_SIZE):
                mb_indices = batch_indices[start:start + MINIBATCH_SIZE]

                _, new_logprob, entropy, new_value = (
                    agent.get_action_and_value(
                        b_obs[mb_indices],
                        b_actions[mb_indices],
                    )
                )

                logratio = new_logprob - b_logprobs[mb_indices]
                ratio = logratio.exp()

                mb_advantages = b_advantages[mb_indices]
                mb_advantages = (
                    mb_advantages - mb_advantages.mean()
                ) / (
                    mb_advantages.std(unbiased=False) + 1e-8
                )

                pg_loss_1 = -mb_advantages * ratio
                pg_loss_2 = -mb_advantages * torch.clamp(
                    ratio,
                    1.0 - CLIP_COEF,
                    1.0 + CLIP_COEF,
                )
                policy_loss = torch.max(
                    pg_loss_1,
                    pg_loss_2,
                ).mean()

                value_loss = 0.5 * (
                    new_value - b_returns[mb_indices]
                ).pow(2).mean()

                entropy_loss = entropy.mean()

                loss = (
                    policy_loss
                    - ENT_COEF * entropy_loss
                    + VF_COEF * value_loss
                )

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    agent.parameters(),
                    MAX_GRAD_NORM,
                )
                optimizer.step()

                with torch.no_grad():
                    approx_kl = (
                        (ratio - 1.0) - logratio
                    ).mean()
                    clip_fraction = (
                        (ratio - 1.0).abs() > CLIP_COEF
                    ).float().mean()

                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropies.append(entropy_loss.item())
                approx_kls.append(approx_kl.item())
                clip_fractions.append(clip_fraction.item())

        # ----------------------------------------------------
        # 7-5. LOGGING
        # ----------------------------------------------------

        if recent_episodes:
            avg_shaped_return = float(np.mean([
                item["shaped_return"] for item in recent_episodes
            ]))
            avg_base_return = float(np.mean([
                item["base_return"] for item in recent_episodes
            ]))
            avg_deliveries = float(np.mean([
                item["deliveries"] for item in recent_episodes
            ]))
            avg_shaping_return = float(np.mean([
                item["shaping_return"] for item in recent_episodes
            ]))
        else:
            avg_shaped_return = 0.0
            avg_base_return = 0.0
            avg_deliveries = 0.0
            avg_shaping_return = 0.0

        mean_potential = (
            float(np.mean(potential_samples))
            if potential_samples else 0.0
        )

        csv_writer.writerow([
            update,
            global_step,
            avg_shaped_return,
            avg_base_return,
            avg_deliveries,
            avg_shaping_return,
            mean_potential,
            float(np.mean(policy_losses)),
            float(np.mean(value_losses)),
            float(np.mean(entropies)),
            float(np.mean(approx_kls)),
            float(np.mean(clip_fractions)),
        ])
        log_file.flush()

        if update % 10 == 0 or update == 1:
            print(
                f"\n[Update {update}/{num_updates}] "
                f"Steps={global_step} | "
                f"ShapedReturn={avg_shaped_return:.3f} | "
                f"BaseReturn={avg_base_return:.3f} | "
                f"Deliveries={avg_deliveries:.2f} | "
                f"Entropy={np.mean(entropies):.4f}"
            )

    # --------------------------------------------------------
    # 8. SAVE MODEL
    # --------------------------------------------------------

    checkpoint = {
        "model_state_dict": agent.state_dict(),
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "n_agents": n_agents,
        "hidden_dim": HIDDEN_DIM,
        "env_id": ENV_ID,
        "seed": SEED,
        "config": {
            "gamma": GAMMA,
            "gae_lambda": GAE_LAMBDA,
            "clip_coef": CLIP_COEF,
            "learning_rate": LEARNING_RATE,
            "num_steps": NUM_STEPS,
            "num_epochs": NUM_EPOCHS,
            "reward_shaping": {
                "method": "potential_based",
                "alpha": SHAPING_ALPHA,
                "carry_bonus": CARRY_BONUS,
            },
        },
    }

    torch.save(checkpoint, MODEL_PATH)

    print("\n========== TRAINING COMPLETED ==========")
    print("Model saved:", MODEL_PATH)
    print("Log saved:", LOG_PATH)

finally:
    env.close()
    log_file.close()
