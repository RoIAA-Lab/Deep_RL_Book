import os

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np


SEED = 1500
np.random.seed(SEED)


class SARSA_Agent:
    """Tabular on-policy SARSA agent for a discrete environment."""

    def __init__(self, env, learning_rate, discount_factor,
                 epsilon_max, epsilon_min, epsilon_decay):
        self.action_space = env.action_space
        self.action_space.seed(SEED)
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon_max
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.q_table = np.zeros(
            (env.observation_space.n, env.action_space.n), dtype=np.float32
        )

    def select_action(self, state, explore=True):
        if explore and np.random.random() < self.epsilon:
            return self.action_space.sample()
        # Random tie-breaking avoids always preferring action 0 initially.
        values = self.q_table[state]
        best_actions = np.flatnonzero(values == values.max())
        return int(np.random.choice(best_actions))

    def learn(self, state, action, reward, next_state, next_action, terminal):
        next_q = 0.0 if terminal else self.q_table[next_state, next_action]
        target = reward + self.discount_factor * next_q
        td_error = target - self.q_table[state, action]
        self.q_table[state, action] += self.learning_rate * td_error

    def update_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        np.save(path, self.q_table)

    def load(self, path):
        loaded = np.load(path)
        if loaded.shape != self.q_table.shape:
            raise ValueError(
                f"Invalid Q-table shape {loaded.shape}; expected {self.q_table.shape}."
            )
        self.q_table = loaded.astype(np.float32, copy=False)


class Model_TrainTest:
    """Train and evaluate SARSA on Gymnasium's Cliff Walking environment."""

    def __init__(self, hyperparams):
        self.train_mode = hyperparams["train_mode"]
        self.RL_load_path = hyperparams["RL_load_path"]
        self.save_path = hyperparams["save_path"]
        self.save_interval = hyperparams["save_interval"]
        self.max_episodes = hyperparams["max_episodes"]
        self.max_steps = hyperparams["max_steps"]
        self.render = hyperparams["render"]
        self.render_fps = hyperparams["render_fps"]

        self.env = gym.make(
            "CliffWalking-v0",
            max_episode_steps=self.max_steps,
            render_mode="human" if self.render else None,
        )
        self.env.metadata["render_fps"] = self.render_fps
        self.agent = SARSA_Agent(
            self.env,
            learning_rate=hyperparams["learning_rate"],
            discount_factor=hyperparams["discount_factor"],
            epsilon_max=hyperparams["epsilon_max"],
            epsilon_min=hyperparams["epsilon_min"],
            epsilon_decay=hyperparams["epsilon_decay"],
        )
        self.reward_history = []

    def train(self):
        total_steps = 0
        for episode in range(1, self.max_episodes + 1):
            state, _ = self.env.reset(seed=SEED + episode)
            action = self.agent.select_action(state)
            episode_reward = 0

            for step in range(1, self.max_steps + 1):
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                terminal = terminated or truncated
                next_action = self.agent.select_action(next_state)
                self.agent.learn(
                    state, action, reward, next_state, next_action, terminal
                )
                episode_reward += reward
                total_steps += 1
                state, action = next_state, next_action
                if terminal:
                    break

            self.reward_history.append(episode_reward)
            self.agent.update_epsilon()

            if episode % self.save_interval == 0 or episode == self.max_episodes:
                self.agent.save(f"{self.save_path}_{episode}.npy")
                print("\n~~~~~~Interval Save: Q-table saved.\n")

            print(
                f"Episode: {episode}, Total Steps: {total_steps}, "
                f"Ep Step: {step}, Raw Reward: {episode_reward:.2f}, "
                f"Epsilon: {self.agent.epsilon:.3f}"
            )

        self.plot_training()
        self.env.close()

    def test(self, max_episodes):
        self.agent.load(self.RL_load_path)
        for episode in range(1, max_episodes + 1):
            state, _ = self.env.reset(seed=SEED + episode)
            episode_reward = 0
            for step in range(1, self.max_steps + 1):
                action = self.agent.select_action(state, explore=False)
                state, reward, terminated, truncated, _ = self.env.step(action)
                episode_reward += reward
                if terminated or truncated:
                    break
            print(f"Episode: {episode}, Steps: {step}, Reward: {episode_reward:.2f}")
        self.env.close()

    def plot_training(self):
        window = min(50, len(self.reward_history))
        moving_average = np.convolve(
            self.reward_history, np.ones(window) / window, mode="valid"
        )
        plt.figure()
        plt.title("SARSA - Cliff Walking Rewards")
        plt.plot(self.reward_history, label="Raw Reward", color="#F6CE3B", alpha=0.7)
        plt.plot(
            np.arange(window - 1, len(self.reward_history)),
            moving_average,
            label=f"SMA {window}",
            color="#385DAA",
        )
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig("./sarsa_reward_plot.png", dpi=300, bbox_inches="tight")
        if self.render:
            plt.show()
        plt.close()


if __name__ == "__main__":
    train_mode = True
    RL_hyperparams = {
        "train_mode": train_mode,
        "RL_load_path": "./cliff_walking/sarsa_q_table_3000.npy",
        "save_path": "./cliff_walking/sarsa_q_table",
        "save_interval": 500,
        "learning_rate": 0.1,
        "discount_factor": 0.99,
        "max_episodes": 3000 if train_mode else 5,
        "max_steps": 200,
        "render": not train_mode,
        "epsilon_max": 1.0 if train_mode else 0.0,
        "epsilon_min": 0.01,
        "epsilon_decay": 0.995,
        "render_fps": 6,
    }

    model = Model_TrainTest(RL_hyperparams)
    if train_mode:
        model.train()
    else:
        model.test(RL_hyperparams["max_episodes"])
