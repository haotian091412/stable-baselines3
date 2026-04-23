"""Teacher model trainer using Stable-Baselines3."""
import os
import sys
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch as th
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import VecEnv


class RewardLoggingCallback(BaseCallback):
    """Callback for logging training rewards."""
    
    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self.reward_history: List[Dict] = []
        self.episode_rewards: List[float] = []
        self.current_reward = 0.0
        
    def _on_step(self) -> bool:
        if self.locals.get("dones") is not None:
            for idx, done in enumerate(self.locals["dones"]):
                if done:
                    if hasattr(self.locals.get("infos", [{}])[idx], "episode"):
                        episode_info = self.locals["infos"][idx].get("episode", {})
                        if "r" in episode_info:
                            episode_reward = float(episode_info["r"])
                            self.episode_rewards.append(episode_reward)
                            self.reward_history.append({
                                "timestep": self.num_timesteps,
                                "reward": episode_reward,
                                "type": "teacher_train"
                            })
        return True


class TeacherTrainer:
    """Trainer for teacher models using SB3 algorithms."""
    
    SUPPORTED_ALGOS = ["PPO", "SAC"]
    
    def __init__(
        self,
        env_id: str = "CartPole-v1",
        algo: str = "PPO",
        n_envs: int = 4,
        device: str = "auto",
        log_dir: str = "./logs",
    ):
        self.env_id = env_id
        self.algo = algo.upper()
        self.n_envs = n_envs
        self.device = device
        self.log_dir = log_dir
        self.model: Optional[PPO | SAC] = None
        self.env: Optional[VecEnv] = None
        self.training_rewards: List[Dict] = []
        self.eval_rewards: List[Dict] = []
        
        if self.algo not in self.SUPPORTED_ALGOS:
            raise ValueError(f"Unsupported algorithm: {algo}. Choose from {self.SUPPORTED_ALGOS}")
        
        os.makedirs(log_dir, exist_ok=True)
    
    def create_env(self) -> VecEnv:
        """Create and return the vectorized environment."""
        self.env = make_vec_env(self.env_id, n_envs=self.n_envs)
        return self.env
    
    def train(
        self,
        total_timesteps: int = 100000,
        policy_kwargs: Optional[Dict] = None,
        learning_rate: float = 3e-4,
        callback: Optional[BaseCallback] = None,
        progress_callback: Optional[Callable] = None,
    ) -> Tuple[PPO | SAC, List[Dict]]:
        """
        Train the teacher model.
        
        Args:
            total_timesteps: Total timesteps for training
            policy_kwargs: Keyword arguments for the policy network
            learning_rate: Learning rate for optimizer
            callback: Optional callback for training
            progress_callback: Callback for progress updates (dict with progress info)
            
        Returns:
            Trained model and training rewards history
        """
        if self.env is None:
            self.create_env()
        
        default_policy_kwargs = dict(net_arch=[256, 256])
        if policy_kwargs is not None:
            default_policy_kwargs.update(policy_kwargs)
        
        if self.algo == "PPO":
            from stable_baselines3 import PPO as Algo
        else:  # SAC
            from stable_baselines3 import SAC as Algo
        
        reward_callback = RewardLoggingCallback()
        
        self.model = Algo(
            "MlpPolicy",
            self.env,
            learning_rate=learning_rate,
            policy_kwargs=default_policy_kwargs,
            verbose=1,
            device=self.device,
            tensorboard_log=os.path.join(self.log_dir, "tensorboard"),
        )
        
        class ProgressCallback(BaseCallback):
            def __init__(self, progress_fn, total_timesteps, verbose=0):
                super().__init__(verbose)
                self.progress_fn = progress_fn
                self.total_timesteps = total_timesteps
                
            def _on_step(self) -> bool:
                if self.progress_fn:
                    progress = min(1.0, self.num_timesteps / self.total_timesteps)
                    self.progress_fn({
                        "phase": "teacher_training",
                        "progress": progress,
                        "timesteps": self.num_timesteps,
                        "total_timesteps": self.total_timesteps,
                    })
                return True
        
        callbacks = [reward_callback]
        if progress_callback:
            callbacks.append(ProgressCallback(progress_callback, total_timesteps))
        if callback:
            callbacks.append(callback)
        
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            progress_bar=False,
        )
        
        self.training_rewards = reward_callback.reward_history
        
        return self.model, self.training_rewards
    
    def evaluate(
        self,
        n_eval_episodes: int = 10,
        deterministic: bool = True,
    ) -> Tuple[float, float]:
        """
        Evaluate the trained teacher model.
        
        Args:
            n_eval_episodes: Number of episodes to evaluate
            deterministic: Whether to use deterministic actions
            
        Returns:
            Mean reward and standard deviation
        """
        if self.model is None:
            raise ValueError("Model not trained yet. Call train() first.")
        
        eval_env = make_vec_env(self.env_id, n_envs=1)
        mean_reward, std_reward = evaluate_policy(
            self.model,
            eval_env,
            n_eval_episodes=n_eval_episodes,
            deterministic=deterministic,
            return_episode_rewards=False,
        )
        eval_env.close()
        
        self.eval_rewards.append({
            "mean_reward": mean_reward,
            "std_reward": std_reward,
            "n_episodes": n_eval_episodes,
        })
        
        return mean_reward, std_reward
    
    def save(self, path: str) -> None:
        """Save the trained model."""
        if self.model is None:
            raise ValueError("Model not trained yet.")
        self.model.save(path)
    
    def load(self, path: str) -> None:
        """Load a pre-trained model."""
        if self.algo == "PPO":
            self.model = PPO.load(path, device=self.device)
        else:
            self.model = SAC.load(path, device=self.device)
        
        if self.env is None:
            self.create_env()
        
        self.model.set_env(self.env)
    
    def get_action(self, observation: np.ndarray, deterministic: bool = True) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Get action from the teacher model."""
        if self.model is None:
            raise ValueError("Model not trained or loaded yet.")
        return self.model.predict(observation, deterministic=deterministic)
    
    def get_action_distribution(self, observation: np.ndarray) -> Dict:
        """
        Get action distribution from the teacher model.
        Returns dict with logits/probs and actions.
        """
        if self.model is None:
            raise ValueError("Model not trained or loaded yet.")
        
        obs_tensor, _ = self.model.policy.obs_to_tensor(observation)
        
        with th.no_grad():
            if hasattr(self.model.policy, "get_distribution"):
                dist = self.model.policy.get_distribution(obs_tensor)
                actions = dist.get_actions(deterministic=True)
                log_probs = dist.log_prob(actions)
                
                return {
                    "actions": actions.cpu().numpy(),
                    "log_probs": log_probs.cpu().numpy(),
                    "distribution": dist,
                }
            else:
                actions, _ = self.model.predict(observation, deterministic=True)
                return {
                    "actions": np.array(actions),
                    "log_probs": None,
                    "distribution": None,
                }
    
    def close(self) -> None:
        """Close the environment."""
        if self.env is not None:
            self.env.close()
