import numpy as np
from gymnasium import Env, spaces
from gymnasium.envs.registration import EnvSpec


class DoubleIntegratorEnv(Env):
    """
    双积分器连续控制系统环境
    
    系统动态：
        状态 x = [p, v]，其中 p 是位置，v 是速度
        控制输入 u（加速度）
        动态方程：
            dp/dt = v
            dv/dt = u
    
    控制目标：将系统从任意初始状态调节到原点 [0, 0]
    
    代价函数（运行代价）：
        L(x, u) = Q * p² + R * u²
        其中 Q 和 R 是权重参数
    
    奖励函数（RL 中使用，为代价的负值）：
        r(x, u) = - (Q * p² + R * u²) + terminal_reward（如果到达目标）
    """
    
    spec = EnvSpec("DoubleIntegrator-v0", "no-entry-point")
    
    def __init__(
        self,
        Q: float = 1.0,
        R: float = 0.1,
        max_control: float = 2.0,
        max_position: float = 5.0,
        max_velocity: float = 5.0,
        dt: float = 0.01,
        max_episode_steps: int = 500,
        goal_tolerance: float = 0.1,
        render_mode: str = "human",
    ):
        """
        初始化双积分器环境
        
        :param Q: 位置代价权重
        :param R: 控制输入代价权重
        :param max_control: 最大控制输入（加速度）
        :param max_position: 最大位置边界
        :param max_velocity: 最大速度边界
        :param dt: 时间步长
        :param max_episode_steps: 每个 episode 的最大步数
        :param goal_tolerance: 目标区域的容差
        :param render_mode: 渲染模式
        """
        super().__init__()
        
        self.Q = Q
        self.R = R
        self.max_control = max_control
        self.max_position = max_position
        self.max_velocity = max_velocity
        self.dt = dt
        self.max_episode_steps = max_episode_steps
        self.goal_tolerance = goal_tolerance
        self.render_mode = render_mode
        
        # 观察空间：位置和速度
        self.observation_space = spaces.Box(
            low=np.array([-max_position, -max_velocity], dtype=np.float32),
            high=np.array([max_position, max_velocity], dtype=np.float32),
            dtype=np.float32,
        )
        
        # 动作空间：控制输入（加速度）
        self.action_space = spaces.Box(
            low=np.array([-max_control], dtype=np.float32),
            high=np.array([max_control], dtype=np.float32),
            dtype=np.float32,
        )
        
        self.state = None
        self.current_step = 0
        
    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        """
        重置环境到初始状态
        
        初始状态从整个状态空间中随机采样
        """
        if seed is not None:
            self.observation_space.seed(seed)
        
        self.current_step = 0
        
        # 从状态空间中随机采样初始状态
        self.state = self.observation_space.sample()
        
        # 确保初始状态不在目标区域内，增加探索性
        while self._is_goal_reached():
            self.state = self.observation_space.sample()
        
        return self.state.copy(), {}
    
    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        """
        执行一个时间步
        
        :param action: 控制输入 u
        :return: (观察, 奖励, 是否终止, 是否截断, 信息字典)
        """
        # 限制控制输入在有效范围内
        u = np.clip(action[0], -self.max_control, self.max_control)
        
        # 获取当前状态
        p, v = self.state
        
        # 欧拉积分更新状态
        # dp/dt = v, dv/dt = u
        p_next = p + v * self.dt
        v_next = v + u * self.dt
        
        # 限制状态在边界内
        p_next = np.clip(p_next, -self.max_position, self.max_position)
        v_next = np.clip(v_next, -self.max_velocity, self.max_velocity)
        
        # 更新状态
        self.state = np.array([p_next, v_next], dtype=np.float32)
        self.current_step += 1
        
        # 计算代价（用于 HJB 对比）
        cost = self.Q * p_next**2 + self.R * u**2
        
        # 计算奖励（代价的负值）
        reward = -cost
        
        # 检查是否到达目标
        goal_reached = self._is_goal_reached()
        
        # 终止条件：到达目标或达到最大步数
        terminated = goal_reached
        truncated = self.current_step >= self.max_episode_steps
        
        # 信息字典
        info = {
            "cost": cost,
            "control_input": u,
            "goal_reached": goal_reached,
            "position": p_next,
            "velocity": v_next,
        }
        
        return self.state.copy(), reward, terminated, truncated, info
    
    def _is_goal_reached(self) -> bool:
        """检查是否到达目标区域"""
        if self.state is None:
            return False
        p, v = self.state
        return abs(p) < self.goal_tolerance and abs(v) < self.goal_tolerance
    
    def get_cost_to_go_analytical(self, state: np.ndarray) -> float:
        """
        计算解析解的代价函数（LQR 解）
        
        对于无限时间 LQR 问题，代价函数为：
        V*(x) = x^T P x
        
        其中 P 是 Riccati 方程的解。
        
        对于双积分器系统：
        A = [[0, 1], [0, 0]], B = [[0], [1]]
        Q = [[Q, 0], [0, 0]]（只惩罚位置），R = [R]
        
        但为了简化，我们使用 Q = [[Q, 0], [0, 0]] 并计算 P
        """
        p, v = state
        
        # 对于更简单的情况，我们可以使用已知的 LQR 解
        # 这里我们使用一个近似的解析解作为参考
        
        # 简化的代价函数（用于测试）
        # 实际的 LQR 解需要解 Riccati 方程
        # 这里我们使用一个简单的二次形式
        k1 = np.sqrt(self.Q / self.R)
        k2 = np.sqrt(2 * k1)
        
        # 近似的最优代价函数
        V = k1 * p**2 + k2 * p * v + self.R * v**2
        
        return V
    
    def get_optimal_control_analytical(self, state: np.ndarray) -> float:
        """
        计算解析解的最优控制（LQR 解）
        
        u* = -R^{-1} B^T P x
        """
        p, v = state
        
        # 简化的 LQR 增益
        # 对于双积分器，最优控制增益可以通过解析计算
        k1 = np.sqrt(self.Q / self.R)
        k2 = np.sqrt(2 * k1)
        
        # 最优控制律
        u_opt = - (k1 * p + k2 * v)
        
        # 限制控制输入
        u_opt = np.clip(u_opt, -self.max_control, self.max_control)
        
        return u_opt
    
    def render(self) -> np.ndarray | None:
        """渲染环境"""
        if self.render_mode == "rgb_array":
            # 简单的渲染，返回状态作为数组
            return self.state.copy()
        if self.state is not None:
            print(f"位置: {self.state[0]:.3f}, 速度: {self.state[1]:.3f}")
        return None
    
    def close(self) -> None:
        pass