import sys
sys.path.insert(0, '/Users/haotianma/Documents/gsb_project/solo/1/stable-baselines3')

import numpy as np
import torch as th
from stable_baselines3 import TD3
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.callbacks import BaseCallback

from rl_solver.envs import ODESolverEnv
from rl_solver.systems import LinearSystem, NonlinearSystem, PendulumSystem, VanDerPolSystem, LorenzSystem
from rl_solver.visualization import plot_learning_curve


class RewardLoggerCallback(BaseCallback):
    """
    记录每个episode的奖励
    """

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.current_episode_reward = 0
        self.current_episode_length = 0

    def _on_step(self) -> bool:
        self.current_episode_reward += self.locals["rewards"][0]
        self.current_episode_length += 1

        if self.locals["dones"][0]:
            self.episode_rewards.append(self.current_episode_reward)
            self.episode_lengths.append(self.current_episode_length)
            self.current_episode_reward = 0
            self.current_episode_length = 0

        return True


def train_td3(
    system,
    x0: np.ndarray,
    t_final: float = 10.0,
    dt_min: float = 1e-4,
    dt_max: float = 0.5,
    lambda_penalty: float = 0.1,
    method: str = "rk4",
    total_timesteps: int = 50000,
    learning_rate: float = 1e-3,
    buffer_size: int = 100000,
    batch_size: int = 256,
    gamma: float = 0.99,
    tau: float = 0.005,
    noise_std: float = 0.1,
    policy_delay: int = 2,
    save_path: str = "td3_ode_solver",
    verbose: int = 1,
):
    """
    训练TD3代理
    """
    print(f"\n{'='*60}")
    print(f"Training TD3 on {system.name} system")
    print(f"{'='*60}")

    env = ODESolverEnv(
        system=system,
        x0=x0,
        t_final=t_final,
        dt_min=dt_min,
        dt_max=dt_max,
        lambda_penalty=lambda_penalty,
        method=method,
    )

    action_dim = env.action_space.shape[-1]
    action_noise = NormalActionNoise(
        mean=np.zeros(action_dim),
        sigma=noise_std * np.ones(action_dim)
    )

    callback = RewardLoggerCallback()

    model = TD3(
        "MlpPolicy",
        env,
        learning_rate=learning_rate,
        buffer_size=buffer_size,
        batch_size=batch_size,
        gamma=gamma,
        tau=tau,
        action_noise=action_noise,
        policy_delay=policy_delay,
        verbose=verbose,
        policy_kwargs=dict(
            net_arch=dict(pi=[256, 256], qf=[256, 256]),
            activation_fn=th.nn.ReLU,
        ),
    )

    print(f"\nStarting training for {total_timesteps} timesteps...")
    model.learn(total_timesteps=total_timesteps, callback=callback, progress_bar=True)
    print("Training completed!")

    model.save(save_path)
    print(f"Model saved to: {save_path}.zip")

    return model, callback.episode_rewards, callback.episode_lengths


def evaluate_td3(
    model,
    system,
    x0: np.ndarray,
    t_final: float = 10.0,
    dt_min: float = 1e-4,
    dt_max: float = 0.5,
    lambda_penalty: float = 0.1,
    method: str = "rk4",
):
    """
    评估训练好的TD3策略
    """
    print(f"\n{'='*60}")
    print(f"Evaluating TD3 policy on {system.name} system")
    print(f"{'='*60}")

    env = ODESolverEnv(
        system=system,
        x0=x0,
        t_final=t_final,
        dt_min=dt_min,
        dt_max=dt_max,
        lambda_penalty=lambda_penalty,
        method=method,
    )

    obs, _ = env.reset()
    done = False
    truncated = False
    total_reward = 0

    while not (done or truncated):
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)
        total_reward += reward

    history = env.history

    result = {
        "final_x": env.x,
        "final_t": env.current_t,
        "total_steps": env.current_step,
        "total_error": env.total_error,
        "total_reward": total_reward,
        "history": history,
    }

    print(f"Total steps: {result['total_steps']}")
    print(f"Total error: {result['total_error']:.6e}")
    print(f"Total reward: {result['total_reward']:.4f}")
    print(f"Average dt: {np.mean(history['dt']):.6f}")

    return result


if __name__ == "__main__":
    print("=" * 60)
    print("TD3 Training and Evaluation Script")
    print("=" * 60)

    system = PendulumSystem()
    x0 = np.array([np.pi / 2, 0.0])
    t_final = 10.0

    model, rewards, lengths = train_td3(
        system=system,
        x0=x0,
        t_final=t_final,
        dt_min=1e-4,
        dt_max=0.5,
        lambda_penalty=0.1,
        method="rk4",
        total_timesteps=50000,
        save_path="td3_pendulum",
    )

    if len(rewards) > 0:
        plot_learning_curve(
            rewards=rewards,
            episode_lengths=lengths,
            save_path="td3_learning_curve.png",
            show=False,
        )

    result = evaluate_td3(
        model=model,
        system=system,
        x0=x0,
        t_final=t_final,
        dt_min=1e-4,
        dt_max=0.5,
        lambda_penalty=0.1,
        method="rk4",
    )

    print("\nTD3 training and evaluation completed!")
