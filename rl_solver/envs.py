from abc import ABC, abstractmethod
from collections import deque
from typing import Optional, Tuple, Dict, Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from rl_solver.systems import System


class NumericalMethod(ABC):
    """
    数值方法的基类
    支持自治系统 dx/dt = f(x) 和非自治系统 dx/dt = f(t, x)
    """

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def step(self, f: callable, x: np.ndarray, dt: float, t: float = 0.0) -> Tuple[np.ndarray, float]:
        """
        执行一步积分
        :param f: 系统函数 f(x, t) = dx/dt
        :param x: 当前状态
        :param dt: 时间步长
        :param t: 当前时间
        :return: (下一个状态, 局部截断误差估计)
        """
        pass


class EulerMethod(NumericalMethod):
    """
    欧拉方法
    x_{n+1} = x_n + dt * f(t_n, x_n)
    局部截断误差估计: 使用步长减半法
    """

    def __init__(self):
        super().__init__("Euler")

    def step(self, f: callable, x: np.ndarray, dt: float, t: float = 0.0) -> Tuple[np.ndarray, float]:
        k1 = f(x, t)
        x_next = x + dt * k1

        x_half1 = x + (dt / 2) * f(x, t)
        k1_half = f(x_half1, t + dt / 2)
        x_half2 = x_half1 + (dt / 2) * k1_half

        error = np.linalg.norm(x_next - x_half2)

        return x_next, error


class RK2Method(NumericalMethod):
    """
    二阶龙格-库塔方法 (改进欧拉 / Heun方法)
    x_{n+1} = x_n + dt * f(t_n + dt/2, x_n + dt/2 * f(t_n, x_n))
    """

    def __init__(self):
        super().__init__("RK2")

    def step(self, f: callable, x: np.ndarray, dt: float, t: float = 0.0) -> Tuple[np.ndarray, float]:
        k1 = f(x, t)
        k2 = f(x + dt / 2 * k1, t + dt / 2)
        x_next = x + dt * k2

        k1_half = f(x, t)
        k2_half = f(x + dt / 4 * k1_half, t + dt / 4)
        x_half1 = x + dt / 2 * k2_half
        
        k1_half2 = f(x_half1, t + dt / 2)
        k2_half2 = f(x_half1 + dt / 4 * k1_half2, t + 3 * dt / 4)
        x_half2 = x_half1 + dt / 2 * k2_half2

        error = np.linalg.norm(x_next - x_half2)

        return x_next, error


class RK4Method(NumericalMethod):
    """
    四阶龙格-库塔方法
    标准RK4：
    k1 = f(t, x)
    k2 = f(t + dt/2, x + dt/2 * k1)
    k3 = f(t + dt/2, x + dt/2 * k2)
    k4 = f(t + dt, x + dt * k3)
    x_{n+1} = x + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
    """

    def __init__(self):
        super().__init__("RK4")

    def step(self, f: callable, x: np.ndarray, dt: float, t: float = 0.0) -> Tuple[np.ndarray, float]:
        k1 = f(x, t)
        k2 = f(x + dt / 2 * k1, t + dt / 2)
        k3 = f(x + dt / 2 * k2, t + dt / 2)
        k4 = f(x + dt * k3, t + dt)
        x_next = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

        dt_half = dt / 2
        
        k1_h1 = f(x, t)
        k2_h1 = f(x + dt_half / 2 * k1_h1, t + dt_half / 2)
        k3_h1 = f(x + dt_half / 2 * k2_h1, t + dt_half / 2)
        k4_h1 = f(x + dt_half * k3_h1, t + dt_half)
        x_half1 = x + dt_half / 6 * (k1_h1 + 2 * k2_h1 + 2 * k3_h1 + k4_h1)
        
        k1_h2 = f(x_half1, t + dt_half)
        k2_h2 = f(x_half1 + dt_half / 2 * k1_h2, t + dt_half + dt_half / 2)
        k3_h2 = f(x_half1 + dt_half / 2 * k2_h2, t + dt_half + dt_half / 2)
        k4_h2 = f(x_half1 + dt_half * k3_h2, t + dt)
        x_half2 = x_half1 + dt_half / 6 * (k1_h2 + 2 * k2_h2 + 2 * k3_h2 + k4_h2)

        error = np.linalg.norm(x_next - x_half2)

        return x_next, error


class RK45Method(NumericalMethod):
    """
    龙格-库塔-费尔贝格方法 (RK45)
    用于自适应步长控制的嵌入方法
    同时计算4阶和5阶解，用差值估计误差
    
    Butcher 表:
    0      |
    1/4    | 1/4
    3/8    | 3/32         9/32
    12/13  | 1932/2197   -7200/2197   7296/2197
    1      | 439/216     -8           3680/513    -845/4104
    1/2    | -8/27        2            -3544/2565   1859/4104    -11/40
    -------------------------------------------------------------------------
           | 16/135       0            6656/12825   28561/56430  -9/50   2/55  (5阶)
           | 25/216       0            1408/2565    2197/4104    -1/5    0     (4阶)
    """

    def __init__(self):
        super().__init__("RK45")

    def step(self, f: callable, x: np.ndarray, dt: float, t: float = 0.0) -> Tuple[np.ndarray, float]:
        k1 = dt * f(x, t)
        k2 = dt * f(x + k1 / 4, t + dt / 4)
        k3 = dt * f(x + 3 * k1 / 32 + 9 * k2 / 32, t + 3 * dt / 8)
        k4 = dt * f(x + 1932 * k1 / 2197 - 7200 * k2 / 2197 + 7296 * k3 / 2197, t + 12 * dt / 13)
        k5 = dt * f(x + 439 * k1 / 216 - 8 * k2 + 3680 * k3 / 513 - 845 * k4 / 4104, t + dt)
        k6 = dt * f(x - 8 * k1 / 27 + 2 * k2 - 3544 * k3 / 2565 + 1859 * k4 / 4104 - 11 * k5 / 40, t + dt / 2)

        x_next_4 = x + 25 * k1 / 216 + 1408 * k3 / 2565 + 2197 * k4 / 4104 - k5 / 5
        x_next_5 = x + 16 * k1 / 135 + 6656 * k3 / 12825 + 28561 * k4 / 56430 - 9 * k5 / 50 + 2 * k6 / 55

        error = np.linalg.norm(x_next_5 - x_next_4)

        return x_next_5, error


class ODESolverEnv(gym.Env):
    """
    常微分方程数值求解器的强化学习环境
    
    状态空间: [当前状态x, 上一步的误差估计, 当前时间, 已用步数]
    动作空间: [下一步的时间步长Δt] (连续动作，需要归一化)
    
    奖励函数: reward = -error - λ * steps
    - error: 当前步的局部截断误差
    - steps: 步数惩罚 (鼓励用更少的步数)
    """

    metadata = {"render.modes": ["human"]}

    def __init__(
        self,
        system: System,
        x0: np.ndarray,
        t_final: float = 10.0,
        dt_min: float = 1e-4,
        dt_max: float = 0.5,
        lambda_penalty: float = 0.1,
        method: str = "rk4",
        max_steps: int = 1000,
        error_tolerance: float = 1e-6,
    ):
        super().__init__()

        self.system = system
        self.x0 = x0.astype(np.float64)
        self.t_final = t_final
        self.dt_min = dt_min
        self.dt_max = dt_max
        self.lambda_penalty = lambda_penalty
        self.max_steps = max_steps
        self.error_tolerance = error_tolerance

        if method.lower() == "euler":
            self.numerical_method = EulerMethod()
        elif method.lower() == "rk2":
            self.numerical_method = RK2Method()
        elif method.lower() == "rk4":
            self.numerical_method = RK4Method()
        elif method.lower() == "rk45":
            self.numerical_method = RK45Method()
        else:
            raise ValueError(f"Unknown method: {method}")

        self.state_dim = self.system.state_dim

        obs_low = np.concatenate([
            np.full(self.state_dim, -np.inf),
            np.array([0.0, 0.0, 0.0])
        ]).astype(np.float32)
        obs_high = np.concatenate([
            np.full(self.state_dim, np.inf),
            np.array([np.inf, t_final, max_steps])
        ]).astype(np.float32)
        self.observation_space = spaces.Box(low=obs_low, high=obs_high, dtype=np.float32)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        self.reset()

    def _action_to_dt(self, action: np.ndarray) -> float:
        """
        将归一化的动作 [-1, 1] 映射到实际的时间步长 [dt_min, dt_max]
        使用对数映射，使小步长有更高的分辨率
        """
        action = np.clip(action[0], -1.0, 1.0)
        
        log_dt_min = np.log(self.dt_min)
        log_dt_max = np.log(self.dt_max)
        
        log_dt = log_dt_min + 0.5 * (action + 1.0) * (log_dt_max - log_dt_min)
        dt = np.exp(log_dt)
        
        return np.clip(dt, self.dt_min, self.dt_max)

    def _get_observation(self) -> np.ndarray:
        """
        构建观测状态: [当前状态x, 上一步误差, 当前时间, 已用步数]
        """
        obs = np.concatenate([
            self.x.astype(np.float32),
            np.array([self.last_error], dtype=np.float32),
            np.array([self.current_t], dtype=np.float32),
            np.array([self.current_step], dtype=np.float32),
        ])
        return obs

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> Tuple[np.ndarray, dict]:
        if seed is not None:
            super().reset(seed=seed)

        self.x = self.x0.copy()
        self.current_t = 0.0
        self.current_step = 0
        self.last_error = 0.0
        self.total_error = 0.0
        self.total_steps = 0

        self.history = {
            "t": [0.0],
            "x": [self.x0.copy()],
            "dt": [],
            "error": [],
            "reward": [],
        }

        return self._get_observation(), {}

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        dt = self._action_to_dt(action)

        dt = min(dt, self.t_final - self.current_t)

        x_next, local_error = self.numerical_method.step(
            lambda x_val, t_val: self.system(x_val, t_val), 
            self.x, dt, self.current_t
        )

        if self.error_tolerance is not None and local_error > self.error_tolerance * 100:
            dt = max(dt / 2, self.dt_min)
            x_next, local_error = self.numerical_method.step(
                lambda x_val, t_val: self.system(x_val, t_val),
                self.x, dt, self.current_t
            )

        exact_x = self.system.exact_solution(self.x0, self.current_t + dt)
        global_error = np.linalg.norm(x_next - exact_x)

        reward = -local_error - self.lambda_penalty * 1.0

        self.x = x_next
        self.current_t += dt
        self.current_step += 1
        self.last_error = local_error
        self.total_error += local_error
        self.total_steps += 1

        self.history["t"].append(self.current_t)
        self.history["x"].append(self.x.copy())
        self.history["dt"].append(dt)
        self.history["error"].append(local_error)
        self.history["reward"].append(reward)

        terminated = False
        truncated = self.current_t >= self.t_final or self.current_step >= self.max_steps

        info = {
            "dt": dt,
            "local_error": local_error,
            "global_error": global_error,
            "current_t": self.current_t,
            "current_step": self.current_step,
        }

        return self._get_observation(), reward, terminated, truncated, info

    def render(self, mode: str = "human") -> None:
        print(f"t={self.current_t:.4f}, x={self.x}, last_error={self.last_error:.2e}, steps={self.current_step}")


class FixedStepSolver:
    """
    固定步长求解器（基准方法1）
    """

    def __init__(
        self,
        system: System,
        x0: np.ndarray,
        dt: float,
        t_final: float = 10.0,
        method: str = "rk4",
    ):
        self.system = system
        self.x0 = x0.astype(np.float64)
        self.dt = dt
        self.t_final = t_final

        if method.lower() == "euler":
            self.numerical_method = EulerMethod()
        elif method.lower() == "rk2":
            self.numerical_method = RK2Method()
        elif method.lower() == "rk4":
            self.numerical_method = RK4Method()
        elif method.lower() == "rk45":
            self.numerical_method = RK45Method()
        else:
            raise ValueError(f"Unknown method: {method}")

        self.history = {
            "t": [0.0],
            "x": [self.x0.copy()],
            "dt": [],
            "error": [],
        }

    def solve(self) -> Dict[str, Any]:
        x = self.x0.copy()
        current_t = 0.0
        total_steps = 0
        total_error = 0.0

        while current_t < self.t_final:
            dt = min(self.dt, self.t_final - current_t)
            
            x_next, local_error = self.numerical_method.step(
                lambda x_val, t_val: self.system(x_val, t_val),
                x, dt, current_t
            )

            exact_x = self.system.exact_solution(self.x0, current_t + dt)
            global_error = np.linalg.norm(x_next - exact_x)

            x = x_next
            current_t += dt
            total_steps += 1
            total_error += local_error

            self.history["t"].append(current_t)
            self.history["x"].append(x.copy())
            self.history["dt"].append(dt)
            self.history["error"].append(local_error)

        return {
            "final_x": x,
            "final_t": current_t,
            "total_steps": total_steps,
            "total_error": total_error,
            "history": self.history,
        }


class AdaptiveStepSolver:
    """
    自适应步长求解器（传统方法，基准方法2）
    使用经典的步长控制策略
    """

    def __init__(
        self,
        system: System,
        x0: np.ndarray,
        t_final: float = 10.0,
        dt_min: float = 1e-4,
        dt_max: float = 0.5,
        tolerance: float = 1e-6,
        method: str = "rk45",
        safety_factor: float = 0.9,
        max_steps: int = 10000,
    ):
        self.system = system
        self.x0 = x0.astype(np.float64)
        self.t_final = t_final
        self.dt_min = dt_min
        self.dt_max = dt_max
        self.tolerance = tolerance
        self.safety_factor = safety_factor
        self.max_steps = max_steps

        if method.lower() == "euler":
            self.numerical_method = EulerMethod()
        elif method.lower() == "rk2":
            self.numerical_method = RK2Method()
        elif method.lower() == "rk4":
            self.numerical_method = RK4Method()
        elif method.lower() == "rk45":
            self.numerical_method = RK45Method()
        else:
            raise ValueError(f"Unknown method: {method}")

        self.history = {
            "t": [0.0],
            "x": [self.x0.copy()],
            "dt": [],
            "error": [],
        }

    def _compute_optimal_dt(self, current_dt: float, error: float, order: int = 4) -> float:
        """
        计算最优的时间步长
        使用经典的自适应步长公式: dt_opt = dt_current * (tol / error)^(1/order)
        """
        if error <= 0:
            return min(current_dt * 2.0, self.dt_max)

        dt_opt = current_dt * self.safety_factor * (self.tolerance / error) ** (1.0 / order)
        
        dt_opt = min(max(dt_opt, self.dt_min), self.dt_max)
        
        return dt_opt

    def solve(self) -> Dict[str, Any]:
        x = self.x0.copy()
        current_t = 0.0
        dt = (self.dt_min + self.dt_max) / 2
        total_steps = 0
        total_error = 0.0
        rejected_steps = 0

        while current_t < self.t_final and total_steps < self.max_steps:
            dt = min(dt, self.t_final - current_t)

            x_next, local_error = self.numerical_method.step(
                lambda x_val, t_val: self.system(x_val, t_val),
                x, dt, current_t
            )

            if local_error > self.tolerance * 10:
                dt = self._compute_optimal_dt(dt, local_error)
                rejected_steps += 1
                continue

            exact_x = self.system.exact_solution(self.x0, current_t + dt)
            global_error = np.linalg.norm(x_next - exact_x)

            x = x_next
            current_t += dt
            total_steps += 1
            total_error += local_error

            self.history["t"].append(current_t)
            self.history["x"].append(x.copy())
            self.history["dt"].append(dt)
            self.history["error"].append(local_error)

            dt = self._compute_optimal_dt(dt, local_error)

        return {
            "final_x": x,
            "final_t": current_t,
            "total_steps": total_steps,
            "total_error": total_error,
            "rejected_steps": rejected_steps,
            "history": self.history,
        }
