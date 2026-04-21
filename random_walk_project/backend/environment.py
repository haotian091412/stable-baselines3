import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Optional, Tuple


class RandomWalkEnv(gym.Env):
    """
    随机游走环境，支持1D和2D空间
    智能体从起点出发，目标是到达目标点
    转移过程带有Gaussian噪声
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}
    
    def __init__(
        self,
        dimension: int = 1,
        start: np.ndarray = None,
        goal: np.ndarray = None,
        noise_scale: float = 0.1,
        max_steps: int = 100,
        goal_threshold: float = 0.5,
        step_size: float = 1.0,
        reward_goal: float = 10.0,
        reward_step: float = -0.1,
        reward_out_of_bounds: float = -5.0,
        bounds: Tuple[float, float] = (-10.0, 10.0),
        render_mode: Optional[str] = None,
    ):
        """
        初始化环境
        
        参数:
            dimension: 空间维度，1或2
            start: 起点坐标，默认为原点
            goal: 目标点坐标，默认为(5, 0)或5.0
            noise_scale: Gaussian噪声标准差
            max_steps: 最大步数
            goal_threshold: 到达目标的阈值距离
            step_size: 每步移动的距离
            reward_goal: 到达目标的奖励
            reward_step: 每步的惩罚
            reward_out_of_bounds: 超出边界的惩罚
            bounds: 空间边界
            render_mode: 渲染模式
        """
        super().__init__()
        
        self.dimension = dimension
        self.noise_scale = noise_scale
        self.max_steps = max_steps
        self.goal_threshold = goal_threshold
        self.step_size = step_size
        self.reward_goal = reward_goal
        self.reward_step = reward_step
        self.reward_out_of_bounds = reward_out_of_bounds
        self.bounds = bounds
        self.render_mode = render_mode
        
        if start is None:
            self.start = np.zeros(dimension, dtype=np.float32)
        else:
            self.start = np.array(start, dtype=np.float32)
        
        if goal is None:
            if dimension == 1:
                self.goal = np.array([5.0], dtype=np.float32)
            else:
                self.goal = np.array([5.0, 0.0], dtype=np.float32)
        else:
            self.goal = np.array(goal, dtype=np.float32)
        
        if dimension == 1:
            self.action_space = spaces.Discrete(2)
        else:
            self.action_space = spaces.Discrete(4)
        
        self.observation_space = spaces.Box(
            low=bounds[0],
            high=bounds[1],
            shape=(dimension,),
            dtype=np.float32
        )
        
        self.state = None
        self.current_step = 0
        self.trajectory = []
    
    def _get_action_direction(self, action: int) -> np.ndarray:
        """将动作转换为移动方向向量"""
        if self.dimension == 1:
            if action == 0:
                return np.array([-self.step_size], dtype=np.float32)
            else:
                return np.array([self.step_size], dtype=np.float32)
        else:
            if action == 0:
                return np.array([-self.step_size, 0.0], dtype=np.float32)
            elif action == 1:
                return np.array([self.step_size, 0.0], dtype=np.float32)
            elif action == 2:
                return np.array([0.0, -self.step_size], dtype=np.float32)
            else:
                return np.array([0.0, self.step_size], dtype=np.float32)
    
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[np.ndarray, dict]:
        """重置环境"""
        super().reset(seed=seed)
        
        self.state = self.start.copy()
        self.current_step = 0
        self.trajectory = [self.state.copy()]
        
        if self.render_mode == "human":
            self.render()
        
        return self.state, {}
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """执行一步"""
        direction = self._get_action_direction(action)
        
        noise = self.np_random.normal(0, self.noise_scale, size=self.dimension).astype(np.float32)
        
        next_state = self.state + direction + noise
        
        next_state = np.clip(next_state, self.bounds[0], self.bounds[1])
        
        distance_to_goal = np.linalg.norm(next_state - self.goal)
        
        out_of_bounds = (np.any(next_state <= self.bounds[0]) or 
                         np.any(next_state >= self.bounds[1]))
        
        if distance_to_goal <= self.goal_threshold:
            reward = self.reward_goal
            terminated = True
        elif out_of_bounds:
            reward = self.reward_out_of_bounds
            terminated = True
        else:
            reward = self.reward_step
            terminated = False
        
        self.current_step += 1
        truncated = self.current_step >= self.max_steps
        
        self.state = next_state
        self.trajectory.append(self.state.copy())
        
        info = {
            "distance_to_goal": distance_to_goal,
            "step": self.current_step,
        }
        
        if self.render_mode == "human":
            self.render()
        
        return self.state, reward, terminated, truncated, info
    
    def render(self):
        """渲染环境（简单的控制台输出）"""
        if self.render_mode == "human":
            if self.dimension == 1:
                print(f"Step: {self.current_step}, State: {self.state[0]:.2f}, Goal: {self.goal[0]:.2f}")
            else:
                print(f"Step: {self.current_step}, State: ({self.state[0]:.2f}, {self.state[1]:.2f}), "
                      f"Goal: ({self.goal[0]:.2f}, {self.goal[1]:.2f})")
    
    def get_trajectory(self) -> list:
        """获取当前轨迹"""
        return self.trajectory.copy()
    
    def get_state_grid(self, grid_size: int = 20) -> Tuple[np.ndarray, np.ndarray]:
        """
        获取状态空间的网格点
        用于可视化策略函数
        """
        if self.dimension == 1:
            x = np.linspace(self.bounds[0], self.bounds[1], grid_size)
            return x, None
        else:
            x = np.linspace(self.bounds[0], self.bounds[1], grid_size)
            y = np.linspace(self.bounds[0], self.bounds[1], grid_size)
            X, Y = np.meshgrid(x, y)
            return X, Y
