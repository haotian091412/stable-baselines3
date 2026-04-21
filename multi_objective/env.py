import gymnasium as gym
import numpy as np
from gymnasium import spaces
from typing import Any, Tuple


class MultiObjectiveEnv(gym.Env):
    """
    多目标优化环境
    动作空间: 连续的 x 值 (0-1)
    目标函数:
        f1 = sin(3 * π * x) + 0.5
        f2 = cos(3 * π * x) + 0.5
    奖励: reward = w1 * f1 + w2 * f2
    
    这两个函数形成一个有意义的 trade-off 关系
    """

    def __init__(
        self,
        w1: float = 0.5,
        w2: float = 0.5,
        ep_length: int = 50,
    ):
        """
        :param w1: 目标 1 的权重
        :param w2: 目标 2 的权重
        :param ep_length: 每个 episode 的步数
        """
        super().__init__()
        
        self.w1 = w1
        self.w2 = w2
        self.ep_length = ep_length
        
        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float32)
        
        self.current_step = 0
        self.state = np.array([0.5], dtype=np.float32)

    def set_weights(self, w1: float, w2: float) -> None:
        """动态设置权重"""
        self.w1 = w1
        self.w2 = w2

    @staticmethod
    def compute_f1(x: float) -> float:
        """计算目标 1 的值"""
        return np.sin(3 * np.pi * x) + 0.5

    @staticmethod
    def compute_f2(x: float) -> float:
        """计算目标 2 的值"""
        return np.cos(3 * np.pi * x) + 0.5

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> Tuple[np.ndarray, dict]:
        if seed is not None:
            super().reset(seed=seed)
        
        self.current_step = 0
        self.state = self.observation_space.sample()
        return self.state, {}

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        x = float(np.clip(action[0], 0.0, 1.0))
        
        f1 = self.compute_f1(x)
        f2 = self.compute_f2(x)
        
        reward = self.w1 * f1 + self.w2 * f2
        
        self.current_step += 1
        terminated = False
        truncated = self.current_step >= self.ep_length
        
        info = {
            "x": x,
            "f1": float(f1),
            "f2": float(f2),
            "w1": self.w1,
            "w2": self.w2,
        }
        
        return self.state, float(reward), terminated, truncated, info

    def render(self, mode: str = "human") -> None:
        pass
