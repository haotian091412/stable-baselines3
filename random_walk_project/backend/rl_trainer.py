import numpy as np
from typing import Dict, Optional, Tuple
import torch as th
from stable_baselines3 import DQN, A2C
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from environment import RandomWalkEnv


class RLTrainer:
    """
    强化学习训练器
    支持使用stable-baselines3训练DQN和A2C策略
    """
    
    def __init__(
        self,
        env_config: Optional[Dict] = None,
        device: str = "auto",
    ):
        """
        初始化训练器
        
        参数:
            env_config: 环境配置字典
            device: 训练设备 (cpu, cuda, auto
        """
        self.env_config = env_config or {}
        self.device = device
        
        self.dqn_model = None
        self.a2c_model = None
        self.env = None
        
        self._create_env()
    
    def _create_env(self):
        """创建环境"""
        self.env = RandomWalkEnv(**self.env_config)
    
    def train_dqn(
        self,
        total_timesteps: int = 50000,
        learning_rate: float = 1e-4,
        buffer_size: int = 100000,
        learning_starts: int = 1000,
        batch_size: int = 64,
        gamma: float = 0.99,
        exploration_fraction: float = 0.1,
        exploration_initial_eps: float = 1.0,
        exploration_final_eps: float = 0.05,
        target_update_interval: int = 1000,
        policy_kwargs: Optional[Dict] = None,
        verbose: int = 1,
        callback=None,
    ) -> DQN:
        """
        训练DQN模型
        
        参数:
            total_timesteps: 总训练步数
            learning_rate: 学习率
            buffer_size: 经验回放缓冲区大小
            learning_starts: 开始学习前的步数
            batch_size: 批次大小
            gamma: 折扣因子
            exploration_fraction: 探索率衰减的比例
            exploration_initial_eps: 初始探索率
            exploration_final_eps: 最终探索率
            target_update_interval: 目标网络更新间隔
            policy_kwargs: 策略网络额外参数
            verbose: 日志级别
            callback: 回调函数
            
        返回:
            训练好的DQN模型
        """
        env = make_vec_env(
            lambda: RandomWalkEnv(**self.env_config),
            n_envs=1,
        )
        
        policy_kwargs = policy_kwargs or {"net_arch": [64, 64]}
        
        self.dqn_model = DQN(
            "MlpPolicy",
            env,
            learning_rate=learning_rate,
            buffer_size=buffer_size,
            learning_starts=learning_starts,
            batch_size=batch_size,
            gamma=gamma,
            exploration_fraction=exploration_fraction,
            exploration_initial_eps=exploration_initial_eps,
            exploration_final_eps=exploration_final_eps,
            target_update_interval=target_update_interval,
            policy_kwargs=policy_kwargs,
            verbose=verbose,
            device=self.device,
            tensorboard_log=None,
        )
        
        self.dqn_model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            progress_bar=False,
        )
        
        return self.dqn_model
    
    def train_a2c(
        self,
        total_timesteps: int = 50000,
        learning_rate: float = 7e-4,
        n_steps: int = 5,
        gamma: float = 0.99,
        gae_lambda: float = 1.0,
        ent_coef: float = 0.0,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        policy_kwargs: Optional[Dict] = None,
        verbose: int = 1,
        callback=None,
    ) -> A2C:
        """
        训练A2C模型
        
        参数:
            total_timesteps: 总训练步数
            learning_rate: 学习率
            n_steps: 每个环境每次更新的步数
            gamma: 折扣因子
            gae_lambda: GAE lambda参数
            ent_coef: 熵系数
            vf_coef: 值函数系数
            max_grad_norm: 梯度裁剪
            policy_kwargs: 策略网络额外参数
            verbose: 日志级别
            callback: 回调函数
            
        返回:
            训练好的A2C模型
        """
        env = make_vec_env(
            lambda: RandomWalkEnv(**self.env_config),
            n_envs=4,
        )
        
        policy_kwargs = policy_kwargs or {"net_arch": [64, 64]}
        
        self.a2c_model = A2C(
            "MlpPolicy",
            env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            gamma=gamma,
            gae_lambda=gae_lambda,
            ent_coef=ent_coef,
            vf_coef=vf_coef,
            max_grad_norm=max_grad_norm,
            policy_kwargs=policy_kwargs,
            verbose=verbose,
            device=self.device,
            tensorboard_log=None,
        )
        
        self.a2c_model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            progress_bar=False,
        )
        
        return self.a2c_model
    
    def get_dqn_action(self, observation: np.ndarray, deterministic: bool = True) -> int:
        """
        使用DQN模型获取动作
        
        参数:
            observation: 观察值
            deterministic: 是否使用确定性策略
            
        返回:
            动作
        """
        if self.dqn_model is None:
            raise ValueError("请先训练DQN模型")
        
        action, _states = self.dqn_model.predict(observation, deterministic=deterministic)
        return int(action)
    
    def get_a2c_action(self, observation: np.ndarray, deterministic: bool = True) -> int:
        """
        使用A2C模型获取动作
        
        参数:
            observation: 观察值
            deterministic: 是否使用确定性策略
            
        返回:
            动作
        """
        if self.a2c_model is None:
            raise ValueError("请先训练A2C模型")
        
        action, _states = self.a2c_model.predict(observation, deterministic=deterministic)
        return int(action)
    
    def evaluate_policy(self, model_type: str, n_eval_episodes: int = 10) -> Dict:
        """
        评估策略性能
        
        参数:
            model_type: 模型类型 ('dqn', 'a2c')
            n_eval_episodes: 评估的episode数量
            
        返回:
            包含评估结果的字典
        """
        if model_type == 'dqn':
            model = self.dqn_model
        elif model_type == 'a2c':
            model = self.a2c_model
        else:
            raise ValueError(f"未知的模型类型: {model_type}")
        
        if model is None:
            raise ValueError(f"请先训练{model_type.upper()}模型")
        
        eval_env = RandomWalkEnv(**self.env_config)
        
        mean_reward, std_reward = evaluate_policy(
            model,
            eval_env,
            n_eval_episodes=n_eval_episodes,
            deterministic=True,
        )
        
        trajectories = []
        total_steps = []
        successes = 0
        
        for _ in range(n_eval_episodes):
            obs, _ = eval_env.reset()
            done = False
            truncated = False
            steps = 0
            
            while not done and not truncated:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, done, truncated, info = eval_env.step(action)
                steps += 1
            
            total_steps.append(steps)
            trajectories.append(eval_env.get_trajectory())
            
            if done and not truncated:
                successes += 1
        
        return {
            "mean_reward": float(mean_reward),
            "std_reward": float(std_reward),
            "mean_steps": float(np.mean(total_steps)),
            "std_steps": float(np.std(total_steps)),
            "success_rate": float(successes / n_eval_episodes),
            "n_eval_episodes": n_eval_episodes,
        }
    
    def get_policy_grid(
        self,
        model_type: str,
        grid_size: int = 20,
        bounds: Tuple[float, float] = (-10.0, 10.0),
        dimension: int = 1,
    ) -> Dict:
        """
        获取策略网格数据，用于可视化
        
        参数:
            model_type: 模型类型 ('dqn', 'a2c')
            grid_size: 网格大小
            bounds: 边界
            dimension: 维度
            
        返回:
            包含策略网格的字典
        """
        if model_type == 'dqn':
            model = self.dqn_model
        elif model_type == 'a2c':
            model = self.a2c_model
        else:
            raise ValueError(f"未知的模型类型: {model_type}")
        
        if model is None:
            raise ValueError(f"请先训练{model_type.upper()}模型")
        
        result = {
            "dimension": dimension,
            "grid_size": grid_size,
            "bounds": bounds,
        }
        
        if dimension == 1:
            x = np.linspace(bounds[0], bounds[1], grid_size)
            policies = []
            
            for xi in x:
                obs = np.array([xi], dtype=np.float32)
                action, _ = model.predict(obs, deterministic=True)
                policies.append(int(action))
            
            result["x"] = x.tolist()
            result["policy"] = policies
        else:
            x = np.linspace(bounds[0], bounds[1], grid_size)
            y = np.linspace(bounds[0], bounds[1], grid_size)
            X, Y = np.meshgrid(x, y)
            
            policies = np.zeros((grid_size, grid_size), dtype=int)
            
            for i in range(grid_size):
                for j in range(grid_size):
                    obs = np.array([X[i, j], Y[i, j]], dtype=np.float32)
                    action, _ = model.predict(obs, deterministic=True)
                    policies[i, j] = int(action)
            
            result["X"] = X.tolist()
            result["Y"] = Y.tolist()
            result["policy"] = policies.tolist()
        
        return result
    
    def run_episode(self, model_type: str, max_steps: Optional[int] = None) -> Dict:
        """
        运行一个episode并返回轨迹
        
        参数:
            model_type: 模型类型 ('dqn', 'a2c', 'random')
            max_steps: 最大步数
            
        返回:
            包含轨迹和统计信息
        """
        env = RandomWalkEnv(**self.env_config)
        obs, _ = env.reset()
        done = False
        truncated = False
        total_reward = 0.0
        steps = 0
        
        if max_steps is None:
            max_steps = self.env_config.get('max_steps', 100)
        
        while not done and not truncated and steps < max_steps:
            if model_type == 'random':
                action = env.action_space.sample()
            elif model_type == 'dqn':
                action = self.get_dqn_action(obs)
            elif model_type == 'a2c':
                action = self.get_a2c_action(obs)
            else:
                raise ValueError(f"未知的模型类型: {model_type}")
            
            obs, reward, done, truncated, info = env.step(action)
            total_reward += reward
            steps += 1
        
        trajectory = env.get_trajectory()
        
        return {
            "trajectory": [s.tolist() for s in trajectory],
            "total_reward": float(total_reward),
            "steps": steps,
            "success": done and not truncated,
            "start": self.env_config.get('start', [0.0] if self.env_config.get('dimension', 1) == 1 else [0.0, 0.0]),
            "goal": self.env_config.get('goal', [5.0] if self.env_config.get('dimension', 1) == 1 else [5.0, 0.0]),
        }
    
    def save_model(self, model_type: str, path: str):
        """保存模型"""
        if model_type == 'dqn':
            if self.dqn_model is None:
                raise ValueError("DQN模型未训练")
            self.dqn_model.save(path)
        elif model_type == 'a2c':
            if self.a2c_model is None:
                raise ValueError("A2C模型未训练")
            self.a2c_model.save(path)
        else:
            raise ValueError(f"未知的模型类型: {model_type}")
    
    def load_model(self, model_type: str, path: str):
        """加载模型"""
        if model_type == 'dqn':
            self.dqn_model = DQN.load(path, device=self.device)
        elif model_type == 'a2c':
            self.a2c_model = A2C.load(path, device=self.device)
        else:
            raise ValueError(f"未知的模型类型: {model_type}")
