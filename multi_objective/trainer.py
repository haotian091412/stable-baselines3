import numpy as np
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass, asdict
import json

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv

from multi_objective.env import MultiObjectiveEnv


@dataclass
class TrainingResult:
    w1: float
    w2: float
    x: float
    f1: float
    f2: float
    reward: float
    is_pareto_optimal: bool = False


class MultiObjectiveTrainer:
    """
    多目标优化训练器
    支持多组权重训练，并生成 Pareto 前沿
    """

    def __init__(
        self,
        algorithm: str = "PPO",
        total_timesteps: int = 10000,
        n_eval_episodes: int = 10,
        seed: int = 42,
        verbose: int = 0,
    ):
        """
        :param algorithm: 使用的算法 ("PPO" 或 "SAC")
        :param total_timesteps: 每组权重的训练步数
        :param n_eval_episodes: 评估时使用的 episode 数
        :param seed: 随机种子
        :param verbose: 日志级别
        """
        self.algorithm = algorithm
        self.total_timesteps = total_timesteps
        self.n_eval_episodes = n_eval_episodes
        self.seed = seed
        self.verbose = verbose
        
        self.results: List[TrainingResult] = []
        self.pareto_front: List[TrainingResult] = []

    def _create_env(self, w1: float, w2: float) -> DummyVecEnv:
        """创建向量化环境"""
        def make_env():
            env = MultiObjectiveEnv(w1=w1, w2=w2, ep_length=50)
            return env
        return DummyVecEnv([make_env])

    def _train_single(self, w1: float, w2: float) -> TrainingResult:
        """训练单个权重组合"""
        env = self._create_env(w1, w2)
        
        if self.algorithm.upper() == "PPO":
            model = PPO(
                "MlpPolicy",
                env,
                verbose=self.verbose,
                seed=self.seed,
                n_steps=64,
                batch_size=16,
                gae_lambda=0.95,
                gamma=0.99,
                n_epochs=10,
                ent_coef=0.0,
                learning_rate=3e-4,
                clip_range=0.2,
            )
        else:
            model = SAC(
                "MlpPolicy",
                env,
                verbose=self.verbose,
                seed=self.seed,
                learning_rate=3e-4,
                buffer_size=10000,
                learning_starts=100,
                batch_size=64,
                tau=0.005,
                gamma=0.99,
            )
        
        model.learn(total_timesteps=self.total_timesteps, progress_bar=False)
        
        f1_values = []
        f2_values = []
        x_values = []
        reward_values = []
        
        for _ in range(self.n_eval_episodes):
            obs = env.reset()
            done = False
            episode_rewards = []
            episode_f1 = []
            episode_f2 = []
            episode_x = []
            
            while not done:
                action, _states = model.predict(obs, deterministic=True)
                obs, reward, done, info = env.step(action)
                
                episode_rewards.append(reward[0])
                if isinstance(info, list) and len(info) > 0:
                    info_dict = info[0]
                    if "f1" in info_dict:
                        episode_f1.append(info_dict["f1"])
                        episode_f2.append(info_dict["f2"])
                        episode_x.append(info_dict["x"])
            
            if episode_f1:
                f1_values.append(np.mean(episode_f1))
                f2_values.append(np.mean(episode_f2))
                x_values.append(np.mean(episode_x))
                reward_values.append(np.mean(episode_rewards))
        
        avg_f1 = float(np.mean(f1_values)) if f1_values else 0.0
        avg_f2 = float(np.mean(f2_values)) if f2_values else 0.0
        avg_x = float(np.mean(x_values)) if x_values else 0.5
        avg_reward = float(np.mean(reward_values)) if reward_values else 0.0
        
        del model
        
        return TrainingResult(
            w1=w1,
            w2=w2,
            x=avg_x,
            f1=avg_f1,
            f2=avg_f2,
            reward=avg_reward,
        )

    def train_multiple_weights(
        self,
        weights: Optional[List[Tuple[float, float]]] = None,
        n_weights: int = 10,
    ) -> List[TrainingResult]:
        """
        训练多组权重组合
        
        :param weights: 自定义权重列表 [(w1, w2), ...]
        :param n_weights: 如果未提供 weights，则生成等间隔的权重数量
        """
        if weights is None:
            weights = []
            for i in range(n_weights):
                w1 = i / (n_weights - 1)
                w2 = 1.0 - w1
                weights.append((w1, w2))
        
        self.results = []
        
        for w1, w2 in weights:
            if self.verbose >= 1:
                print(f"Training with weights w1={w1:.2f}, w2={w2:.2f}")
            result = self._train_single(w1, w2)
            self.results.append(result)
        
        self._compute_pareto_front()
        
        return self.results

    def _compute_pareto_front(self) -> None:
        """计算 Pareto 前沿"""
        if not self.results:
            self.pareto_front = []
            return
        
        points = np.array([[r.f1, r.f2] for r in self.results])
        
        is_pareto = np.ones(len(self.results), dtype=bool)
        
        for i in range(len(self.results)):
            for j in range(len(self.results)):
                if i == j:
                    continue
                if (points[j, 0] >= points[i, 0] and points[j, 1] > points[i, 1]) or \
                   (points[j, 0] > points[i, 0] and points[j, 1] >= points[i, 1]):
                    is_pareto[i] = False
                    break
        
        for i, result in enumerate(self.results):
            result.is_pareto_optimal = bool(is_pareto[i])
        
        self.pareto_front = [r for r in self.results if r.is_pareto_optimal]
        
        self.pareto_front.sort(key=lambda x: x.f1)

    def get_results_as_dict(self) -> List[Dict[str, Any]]:
        """获取所有结果的字典形式"""
        return [asdict(r) for r in self.results]

    def get_pareto_front_as_dict(self) -> List[Dict[str, Any]]:
        """获取 Pareto 前沿的字典形式"""
        return [asdict(r) for r in self.pareto_front]

    def save_results(self, filepath: str) -> None:
        """保存结果到 JSON 文件"""
        data = {
            "results": self.get_results_as_dict(),
            "pareto_front": self.get_pareto_front_as_dict(),
            "algorithm": self.algorithm,
            "total_timesteps": self.total_timesteps,
        }
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)

    def load_results(self, filepath: str) -> None:
        """从 JSON 文件加载结果"""
        with open(filepath, "r") as f:
            data = json.load(f)
        
        self.results = [TrainingResult(**r) for r in data["results"]]
        self.pareto_front = [TrainingResult(**r) for r in data["pareto_front"]]
        self.algorithm = data.get("algorithm", "PPO")
        self.total_timesteps = data.get("total_timesteps", 10000)

    def find_closest_result(self, w1: float, w2: float) -> Optional[TrainingResult]:
        """
        找到与给定权重最接近的训练结果
        """
        if not self.results:
            return None
        
        min_dist = float("inf")
        closest = None
        
        for r in self.results:
            dist = np.sqrt((r.w1 - w1) ** 2 + (r.w2 - w2) ** 2)
            if dist < min_dist:
                min_dist = dist
                closest = r
        
        return closest
