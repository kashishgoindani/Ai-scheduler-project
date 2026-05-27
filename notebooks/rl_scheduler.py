"""
05_rl_scheduler.py
Intelligent Adaptive Study Planner - Phase 5: Adaptive Scheduling with Reinforcement Learning
Uses a custom OpenAI Gym environment + Q-Learning (tabular) as the lightweight default.
Optional: swap Q-Learning for PPO via Stable-Baselines3 (see USE_SB3 flag).
"""

import numpy as np
import pandas as pd
import random
import math
import os
import pickle
import warnings
warnings.filterwarnings("ignore")

# ── Optional Stable-Baselines3 / Gym ──────────────────────
USE_SB3 = False          # set True if stable-baselines3 is installed
try:
    import gym
    from gym import spaces
    GYM_AVAILABLE = True
except ImportError:
    GYM_AVAILABLE = False
    print("[WARN] gym not installed – using built-in tabular environment.")

if USE_SB3 and GYM_AVAILABLE:
    try:
        from stable_baselines3 import PPO
        SB3_AVAILABLE = True
    except ImportError:
        SB3_AVAILABLE = False
        print("[WARN] stable-baselines3 not installed – falling back to Q-learning.")
else:
    SB3_AVAILABLE = False


# ─────────────────────────────────────────────
# 1. STUDY ENVIRONMENT  (custom Gym-compatible)
# ─────────────────────────────────────────────

class StudyEnvironment:
    """
    State  : [hours_remaining per subject, day_of_week]
    Action : which subject to study for 1 session
    Reward : positive for reducing weak-subject hours before deadline,
             negative for missing sessions or deadline overruns.
    """

    SUBJECTS = ["Math", "Science", "English", "History", "CS"]

    def __init__(
        self,
        hours_needed:      dict  = None,
        weakness_scores:   dict  = None,
        days_to_deadline:  dict  = None,
        session_hours:     float = 1.0,
        max_days:          int   = 30,
    ):
        n = len(self.SUBJECTS)
        self.session_hours    = session_hours
        self.max_days         = max_days

        self.hours_needed     = hours_needed or {s: random.randint(4, 12) for s in self.SUBJECTS}
        self.weakness_scores  = weakness_scores or {s: random.uniform(0.2, 0.9) for s in self.SUBJECTS}
        self.days_to_deadline = days_to_deadline or {s: random.randint(5, 20) for s in self.SUBJECTS}

        self.action_space_n   = n           # discrete: pick one subject
        self.obs_dim          = n + 1       # hours_remaining × n + day_of_week

        self.reset()

    # ── Gym interface ──────────────────────────────────────
    def reset(self):
        self.hours_remaining = {s: float(self.hours_needed[s]) for s in self.SUBJECTS}
        self.current_day     = 1
        self.done            = False
        self.history         = []
        return self._obs()

    def step(self, action: int):
        assert not self.done, "Environment is done – call reset()."

        subject = self.SUBJECTS[action]
        reward  = 0.0

        if self.hours_remaining[subject] > 0:
            studied = min(self.session_hours, self.hours_remaining[subject])
            self.hours_remaining[subject] -= studied

            # Reward: weighted by weakness and deadline urgency
            urgency = self.weakness_scores[subject] / max(self.days_to_deadline[subject] - self.current_day + 1, 1)
            reward  = studied * (1 + urgency * 2)
        else:
            reward = -0.5          # penalty for studying already-done subject

        # Deadline penalty
        for s in self.SUBJECTS:
            deadline_day = self.days_to_deadline[s]
            if self.current_day > deadline_day and self.hours_remaining[s] > 0:
                reward -= self.hours_remaining[s] * 1.5   # heavy penalty

        self.history.append({
            "Day":     self.current_day,
            "Subject": subject,
            "Hours":   self.session_hours,
            "Reward":  round(reward, 3),
        })

        self.current_day += 1
        if self.current_day > self.max_days or all(h <= 0 for h in self.hours_remaining.values()):
            self.done = True

        return self._obs(), reward, self.done, {}

    def _obs(self):
        obs = [self.hours_remaining[s] for s in self.SUBJECTS]
        obs.append(self.current_day % 7)    # day of week (0–6)
        return np.array(obs, dtype=np.float32)

    def render(self):
        print(f"Day {self.current_day:3d} | Remaining: " +
              " | ".join(f"{s}: {self.hours_remaining[s]:.1f}h" for s in self.SUBJECTS))


# ─────────────────────────────────────────────
# 2. Q-LEARNING AGENT
# ─────────────────────────────────────────────

class QLearningAgent:
    """
    Tabular Q-Learning with discretised state space.
    Works without any external RL library.
    """

    def __init__(
        self,
        n_actions:   int,
        alpha:       float = 0.1,       # learning rate
        gamma:       float = 0.95,      # discount factor
        epsilon:     float = 1.0,       # initial exploration rate
        eps_min:     float = 0.05,
        eps_decay:   float = 0.995,
        bins:        int   = 5,         # discretisation bins per feature
    ):
        self.n_actions   = n_actions
        self.alpha       = alpha
        self.gamma       = gamma
        self.epsilon     = epsilon
        self.eps_min     = eps_min
        self.eps_decay   = eps_decay
        self.bins        = bins
        self.q_table     = {}           # state_key → np.array of Q-values

    def _discretise(self, obs: np.ndarray) -> tuple:
        """Bin each observation feature into `self.bins` buckets."""
        return tuple(int(min(v, 20) // (20 / self.bins)) for v in obs)

    def _get_q(self, state_key: tuple) -> np.ndarray:
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(self.n_actions)
        return self.q_table[state_key]

    def choose_action(self, obs: np.ndarray) -> int:
        if random.random() < self.epsilon:
            return random.randrange(self.n_actions)
        state_key = self._discretise(obs)
        return int(np.argmax(self._get_q(state_key)))

    def learn(self, obs, action, reward, next_obs, done):
        s  = self._discretise(obs)
        s2 = self._discretise(next_obs)

        q_vals      = self._get_q(s)
        q_next_max  = 0.0 if done else np.max(self._get_q(s2))

        td_target   = reward + self.gamma * q_next_max
        q_vals[action] += self.alpha * (td_target - q_vals[action])

        # Decay epsilon
        self.epsilon = max(self.eps_min, self.epsilon * self.eps_decay)

    def save(self, path: str = "../data/q_table.pkl"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.q_table, f)
        print(f"  ✔ Q-table saved → {path}  ({len(self.q_table)} states)")

    def load(self, path: str = "../data/q_table.pkl"):
        with open(path, "rb") as f:
            self.q_table = pickle.load(f)
        self.epsilon = self.eps_min     # exploit, don't explore
        print(f"  ✔ Q-table loaded ({len(self.q_table)} states)")


# ─────────────────────────────────────────────
# 3. TRAINING LOOP
# ─────────────────────────────────────────────

def train_q_agent(
    env: StudyEnvironment,
    n_episodes: int = 500,
    verbose_every: int = 100,
) -> QLearningAgent:

    agent = QLearningAgent(n_actions=env.action_space_n)
    episode_rewards = []

    print("\n" + "=" * 55)
    print("Q-LEARNING TRAINING")
    print("=" * 55)

    for ep in range(1, n_episodes + 1):
        obs  = env.reset()
        total_reward = 0.0

        while not env.done:
            action              = agent.choose_action(obs)
            next_obs, r, done, _ = env.step(action)
            agent.learn(obs, action, r, next_obs, done)
            obs          = next_obs
            total_reward += r

        episode_rewards.append(total_reward)

        if ep % verbose_every == 0:
            avg = np.mean(episode_rewards[-verbose_every:])
            print(f"  Episode {ep:4d}/{n_episodes}  avg reward: {avg:+.2f}  ε: {agent.epsilon:.3f}")

    agent.save()
    return agent, episode_rewards


# ─────────────────────────────────────────────
# 4. GENERATE ADAPTIVE PLAN  (inference)
# ─────────────────────────────────────────────

def generate_adaptive_plan(
    agent: QLearningAgent,
    env: StudyEnvironment,
) -> pd.DataFrame:
    """Run one episode with the trained agent (ε=0) and return the plan."""
    agent.epsilon = 0.0     # pure exploitation
    obs  = env.reset()

    while not env.done:
        action = agent.choose_action(obs)
        obs, _, done, _ = env.step(action)

    df = pd.DataFrame(env.history)
    print("\nAdaptive Schedule (RL Agent):")
    print(df.to_string(index=False))
    total_r = df["Reward"].sum()
    print(f"\nTotal cumulative reward: {total_r:.2f}")
    return df


# ─────────────────────────────────────────────
# 5. REWARD CURVE PLOT
# ─────────────────────────────────────────────

def plot_reward_curve(rewards: list, save_path: str = "../data/plots/rl_rewards.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    window = max(1, len(rewards) // 20)
    smoothed = pd.Series(rewards).rolling(window).mean()

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(rewards, alpha=0.3, color="steelblue", label="Episode Reward")
    ax.plot(smoothed, color="steelblue", lw=2, label=f"Rolling Mean ({window} ep)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.set_title("Q-Learning Training Curve", fontsize=13, fontweight="bold")
    ax.legend()
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
    print(f"  ✔ Reward curve saved → {save_path}")


# ─────────────────────────────────────────────
# 6. MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    hours_needed     = {"Math": 10, "Science": 8, "English": 5, "History": 6, "CS": 9}
    weakness_scores  = {"Math": 0.85, "Science": 0.60, "English": 0.30, "History": 0.75, "CS": 0.50}
    days_to_deadline = {"Math": 7, "Science": 14, "English": 10, "History": 5, "CS": 12}

    env = StudyEnvironment(
        hours_needed=hours_needed,
        weakness_scores=weakness_scores,
        days_to_deadline=days_to_deadline,
        session_hours=1.0,
        max_days=30,
    )

    agent, rewards = train_q_agent(env, n_episodes=500, verbose_every=100)
    plot_reward_curve(rewards)

    print("\n[INFERENCE] Generating adaptive plan with trained agent …")
    df_plan = generate_adaptive_plan(agent, env)
    df_plan.to_csv("../data/rl_schedule.csv", index=False)
    print("[DONE] RL schedule saved → ../data/rl_schedule.csv")