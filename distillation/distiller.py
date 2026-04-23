"""Policy Distillation module for compressing RL policies."""
import os
import sys
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from gymnasium import spaces
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.preprocessing import preprocess_obs
from stable_baselines3.common.torch_layers import create_mlp
from stable_baselines3.common.type_aliases import GymEnv
from stable_baselines3.common.utils import obs_as_tensor


class SimpleStudentPolicy(nn.Module):
    """
    Simple student policy network for distillation.
    Supports both discrete and continuous action spaces.
    """
    
    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Space,
        net_arch: List[int] = [64, 64],
        activation_fn: type[nn.Module] = nn.Tanh,
        device: th.device = th.device("cpu"),
    ):
        super().__init__()
        
        self.observation_space = observation_space
        self.action_space = action_space
        self.net_arch = net_arch
        self.device = device
        
        if isinstance(observation_space, spaces.Box):
            obs_dim = int(np.prod(observation_space.shape))
        else:
            obs_dim = observation_space.shape[0] if observation_space.shape else 1
        
        if isinstance(action_space, spaces.Discrete):
            self.action_dim = action_space.n
            self.is_discrete = True
        elif isinstance(action_space, spaces.Box):
            self.action_dim = int(np.prod(action_space.shape))
            self.is_discrete = False
        else:
            raise ValueError(f"Unsupported action space: {type(action_space)}")
        
        mlp_layers = create_mlp(obs_dim, self.action_dim, net_arch, activation_fn)
        self.network = nn.Sequential(*mlp_layers)
        
        self.log_std: Optional[nn.Parameter] = None
        if not self.is_discrete:
            self.log_std = nn.Parameter(th.zeros(self.action_dim, device=device))
        
        self.to(device)
    
    def forward(self, obs: th.Tensor) -> Union[th.Tensor, Tuple[th.Tensor, th.Tensor]]:
        features = obs.flatten(1) if obs.dim() > 2 else obs
        logits = self.network(features)
        
        if self.is_discrete:
            return logits
        else:
            mean = th.tanh(logits)
            log_std = self.log_std
            std = th.exp(log_std)
            return mean, std
    
    def get_action(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        self.eval()
        with th.no_grad():
            obs_tensor = obs_as_tensor(obs, self.device)
            if self.is_discrete:
                logits = self.forward(obs_tensor)
                if deterministic:
                    action = th.argmax(logits, dim=-1)
                else:
                    action = th.multinomial(F.softmax(logits, dim=-1), 1).squeeze(-1)
            else:
                mean, std = self.forward(obs_tensor)
                if deterministic:
                    action = mean
                else:
                    action = mean + std * th.randn_like(mean)
                    action = th.clamp(action, -1.0, 1.0)
        
        return action.cpu().numpy()
    
    def get_logits_and_probs(self, obs: th.Tensor) -> Dict:
        if self.is_discrete:
            logits = self.forward(obs)
            probs = F.softmax(logits, dim=-1)
            log_probs = F.log_softmax(logits, dim=-1)
            return {
                "logits": logits,
                "probs": probs,
                "log_probs": log_probs,
            }
        else:
            mean, std = self.forward(obs)
            dist = th.distributions.Normal(mean, std)
            return {
                "mean": mean,
                "std": std,
                "dist": dist,
            }


class PolicyDistiller:
    """
    Policy Distillation for compressing RL policies.
    
    Main steps:
    1. Collect demonstrations from teacher policy
    2. Train student policy via supervised learning (MSE or KL divergence)
    3. Evaluate and compare teacher vs student
    """
    
    LOSS_TYPES = ["MSE", "KL"]
    
    def __init__(
        self,
        teacher_model: Union[PPO, SAC],
        env_id: str = "CartPole-v1",
        device: str = "auto",
        log_dir: str = "./logs",
    ):
        self.teacher = teacher_model
        self.env_id = env_id
        self.log_dir = log_dir
        
        if device == "auto":
            self.device = th.device("cuda" if th.cuda.is_available() else "cpu")
        else:
            self.device = th.device(device)
        
        self.student: Optional[SimpleStudentPolicy] = None
        self.env = make_vec_env(env_id, n_envs=1)
        
        self.loss_history: List[Dict] = []
        self.student_rewards: List[Dict] = []
        self.action_comparisons: List[Dict] = []
        
        os.makedirs(log_dir, exist_ok=True)
    
    def collect_demonstrations(
        self,
        n_timesteps: int = 10000,
        deterministic: bool = True,
    ) -> Dict[str, np.ndarray]:
        """
        Collect demonstrations from the teacher policy.
        
        Args:
            n_timesteps: Number of timesteps to collect
            deterministic: Whether to use deterministic teacher actions
            
        Returns:
            Dictionary containing observations, teacher_actions, teacher_log_probs (if available)
        """
        observations = []
        teacher_actions = []
        teacher_log_probs = []
        teacher_distributions = []
        
        obs = self.env.reset()
        episode_count = 0
        
        for step in range(n_timesteps):
            observations.append(obs.copy())
            
            with th.no_grad():
                if hasattr(self.teacher.policy, "get_distribution"):
                    obs_tensor, _ = self.teacher.policy.obs_to_tensor(obs)
                    dist = self.teacher.policy.get_distribution(obs_tensor)
                    if deterministic:
                        action_tensor = dist.get_actions(deterministic=True)
                    else:
                        action_tensor = dist.get_actions(deterministic=False)
                    log_prob = dist.log_prob(action_tensor)
                    
                    action = action_tensor.cpu().numpy()
                    teacher_actions.append(action)
                    teacher_log_probs.append(log_prob.cpu().numpy())
                    
                    if hasattr(dist, "distribution"):
                        if hasattr(dist.distribution, "logits"):
                            teacher_distributions.append({
                                "type": "categorical",
                                "logits": dist.distribution.logits.cpu().numpy(),
                            })
                        elif hasattr(dist.distribution, "loc"):
                            teacher_distributions.append({
                                "type": "gaussian",
                                "mean": dist.distribution.loc.cpu().numpy(),
                                "std": dist.distribution.scale.cpu().numpy(),
                            })
                else:
                    action, _ = self.teacher.predict(obs, deterministic=deterministic)
                    teacher_actions.append(action)
                    teacher_log_probs.append(None)
            
            obs, rewards, dones, infos = self.env.step(action)
            
            for done, info in zip(dones, infos):
                if done and "episode" in info:
                    episode_count += 1
        
        return {
            "observations": np.concatenate(observations),
            "teacher_actions": np.concatenate(teacher_actions),
            "teacher_log_probs": np.array(teacher_log_probs) if teacher_log_probs[0] is not None else None,
            "teacher_distributions": teacher_distributions if teacher_distributions else None,
        }
    
    def create_student(
        self,
        net_arch: List[int] = [64, 64],
        activation_fn: type[nn.Module] = nn.Tanh,
    ) -> SimpleStudentPolicy:
        """
        Create a student policy network.
        
        Args:
            net_arch: Network architecture (list of hidden layer sizes)
            activation_fn: Activation function for hidden layers
            
        Returns:
            Student policy network
        """
        self.student = SimpleStudentPolicy(
            observation_space=self.env.observation_space,
            action_space=self.env.action_space,
            net_arch=net_arch,
            activation_fn=activation_fn,
            device=self.device,
        )
        return self.student
    
    def train_student(
        self,
        demonstrations: Dict[str, np.ndarray],
        n_epochs: int = 100,
        batch_size: int = 64,
        learning_rate: float = 1e-3,
        loss_type: str = "MSE",
        temperature: float = 1.0,
        progress_callback: Optional[Callable] = None,
    ) -> Tuple[SimpleStudentPolicy, List[Dict]]:
        """
        Train the student policy via supervised learning.
        
        Args:
            demonstrations: Collected demonstrations from teacher
            n_epochs: Number of training epochs
            batch_size: Batch size for training
            learning_rate: Learning rate for optimizer
            loss_type: Loss function type ("MSE" or "KL")
            temperature: Temperature for softening distributions (KL loss only)
            progress_callback: Callback for progress updates
            
        Returns:
            Trained student policy and loss history
        """
        if self.student is None:
            raise ValueError("Student policy not created. Call create_student() first.")
        
        if loss_type not in self.LOSS_TYPES:
            raise ValueError(f"Unsupported loss type: {loss_type}. Choose from {self.LOSS_TYPES}")
        
        observations = demonstrations["observations"]
        teacher_actions = demonstrations["teacher_actions"]
        teacher_log_probs = demonstrations.get("teacher_log_probs")
        
        n_samples = len(observations)
        n_batches = max(1, n_samples // batch_size)
        
        optimizer = th.optim.Adam(self.student.parameters(), lr=learning_rate)
        
        self.loss_history = []
        self.student.train()
        
        is_discrete = isinstance(self.env.action_space, spaces.Discrete)
        
        for epoch in range(n_epochs):
            epoch_loss = 0.0
            indices = np.random.permutation(n_samples)
            
            for batch_idx in range(n_batches):
                start_idx = batch_idx * batch_size
                end_idx = min((batch_idx + 1) * batch_size, n_samples)
                batch_indices = indices[start_idx:end_idx]
                
                batch_obs = observations[batch_indices]
                batch_teacher_actions = teacher_actions[batch_indices]
                
                obs_tensor = obs_as_tensor(batch_obs, self.device)
                teacher_actions_tensor = obs_as_tensor(batch_teacher_actions, self.device)
                
                optimizer.zero_grad()
                
                if is_discrete:
                    student_output = self.student.get_logits_and_probs(obs_tensor)
                    
                    if loss_type == "MSE":
                        teacher_actions_one_hot = F.one_hot(
                            teacher_actions_tensor.long(), 
                            num_classes=self.student.action_dim
                        ).float()
                        loss = F.mse_loss(
                            F.softmax(student_output["logits"] / temperature, dim=-1),
                            teacher_actions_one_hot
                        )
                    else:
                        teacher_logits = th.log(
                            F.one_hot(teacher_actions_tensor.long(), num_classes=self.student.action_dim).float() + 1e-8
                        )
                        teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
                        student_log_probs = F.log_softmax(student_output["logits"] / temperature, dim=-1)
                        loss = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * (temperature ** 2)
                else:
                    mean, std = self.student(obs_tensor)
                    
                    if loss_type == "MSE":
                        loss = F.mse_loss(mean, teacher_actions_tensor)
                    else:
                        teacher_dist = th.distributions.Normal(teacher_actions_tensor, th.ones_like(teacher_actions_tensor) * 0.1)
                        student_dist = th.distributions.Normal(mean, std)
                        loss = th.mean(th.distributions.kl_divergence(student_dist, teacher_dist))
                
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
            
            avg_epoch_loss = epoch_loss / n_batches
            self.loss_history.append({
                "epoch": epoch,
                "loss": avg_epoch_loss,
                "loss_type": loss_type,
            })
            
            if progress_callback:
                progress = (epoch + 1) / n_epochs
                progress_callback({
                    "phase": "student_training",
                    "progress": progress,
                    "epoch": epoch + 1,
                    "total_epochs": n_epochs,
                    "loss": avg_epoch_loss,
                })
            
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}/{n_epochs}, Loss: {avg_epoch_loss:.6f}")
        
        return self.student, self.loss_history
    
    def evaluate_student(
        self,
        n_eval_episodes: int = 10,
        deterministic: bool = True,
    ) -> Tuple[float, float]:
        """
        Evaluate the student policy.
        
        Args:
            n_eval_episodes: Number of evaluation episodes
            deterministic: Whether to use deterministic actions
            
        Returns:
            Mean reward and standard deviation
        """
        if self.student is None:
            raise ValueError("Student policy not trained yet.")
        
        eval_env = make_vec_env(self.env_id, n_envs=1)
        all_rewards = []
        episode_rewards = []
        
        obs = eval_env.reset()
        current_reward = 0.0
        
        while len(all_rewards) < n_eval_episodes:
            action = self.student.get_action(obs, deterministic=deterministic)
            obs, rewards, dones, infos = eval_env.step(action)
            current_reward += rewards[0]
            
            if dones[0]:
                all_rewards.append(current_reward)
                self.student_rewards.append({
                    "episode": len(all_rewards),
                    "reward": current_reward,
                    "type": "student_eval",
                })
                current_reward = 0.0
                obs = eval_env.reset()
        
        eval_env.close()
        
        mean_reward = float(np.mean(all_rewards))
        std_reward = float(np.std(all_rewards))
        
        return mean_reward, std_reward
    
    def compare_actions(
        self,
        n_steps: int = 100,
        deterministic: bool = True,
    ) -> List[Dict]:
        """
        Compare teacher and student actions on the same observations.
        
        Args:
            n_steps: Number of steps to compare
            deterministic: Whether to use deterministic actions
            
        Returns:
            List of comparison dictionaries
        """
        if self.student is None:
            raise ValueError("Student policy not trained yet.")
        
        self.action_comparisons = []
        obs = self.env.reset()
        
        for step in range(n_steps):
            with th.no_grad():
                teacher_action, _ = self.teacher.predict(obs, deterministic=deterministic)
                student_action = self.student.get_action(obs, deterministic=deterministic)
            
            if isinstance(self.env.action_space, spaces.Discrete):
                action_match = bool(teacher_action[0] == student_action[0])
            else:
                action_match = bool(np.allclose(teacher_action, student_action, atol=0.1))
            
            def convert_to_native(val):
                if hasattr(val, 'item'):
                    return val.item()
                if isinstance(val, np.ndarray):
                    return val.tolist()
                if isinstance(val, (np.int64, np.int32, np.int16)):
                    return int(val)
                if isinstance(val, (np.float64, np.float32, np.float16)):
                    return float(val)
                return val
            
            t_action = teacher_action[0] if len(teacher_action.shape) > 0 else teacher_action
            s_action = student_action[0] if len(student_action.shape) > 0 else student_action
            
            self.action_comparisons.append({
                "step": step,
                "teacher_action": convert_to_native(t_action),
                "student_action": convert_to_native(s_action),
                "match": action_match,
            })
            
            obs, _, dones, _ = self.env.step(teacher_action)
            
            if dones[0]:
                obs = self.env.reset()
        
        return self.action_comparisons
    
    def get_student_size(self) -> Dict[str, int]:
        """Get student model size statistics."""
        if self.student is None:
            return {"params": 0, "layers": 0}
        
        total_params = sum(p.numel() for p in self.student.parameters())
        return {
            "params": total_params,
            "layers": len(self.student.net_arch) + 2,
            "net_arch": self.student.net_arch,
        }
    
    def save_student(self, path: str) -> None:
        """Save the student model."""
        if self.student is None:
            raise ValueError("Student policy not trained yet.")
        
        save_dict = {
            "state_dict": self.student.state_dict(),
            "observation_space": self.env.observation_space,
            "action_space": self.env.action_space,
            "net_arch": self.student.net_arch,
            "is_discrete": self.student.is_discrete,
            "action_dim": self.student.action_dim,
        }
        th.save(save_dict, path)
    
    def load_student(self, path: str) -> None:
        """Load a pre-trained student model."""
        save_dict = th.load(path, map_location=self.device, weights_only=False)
        
        self.student = SimpleStudentPolicy(
            observation_space=save_dict["observation_space"],
            action_space=save_dict["action_space"],
            net_arch=save_dict["net_arch"],
            device=self.device,
        )
        self.student.load_state_dict(save_dict["state_dict"])
    
    def close(self) -> None:
        """Close environments."""
        if self.env is not None:
            self.env.close()
