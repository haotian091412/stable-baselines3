from abc import ABC, abstractmethod
from typing import Callable, Optional

import numpy as np


class System(ABC):
    """
    微分方程系统的基类
    支持自治系统 dx/dt = f(x) 和非自治系统 dx/dt = f(t, x)
    """

    def __init__(self, name: str, state_dim: int):
        self.name = name
        self.state_dim = state_dim

    @abstractmethod
    def __call__(self, x: np.ndarray, t: float = 0.0) -> np.ndarray:
        """
        计算 f(x, t) = dx/dt
        :param x: 当前状态
        :param t: 当前时间（对于自治系统可以忽略）
        :return: 导数 dx/dt
        """
        pass

    @abstractmethod
    def exact_solution(self, x0: np.ndarray, t: float) -> np.ndarray:
        """
        精确解（如果有的话），用于计算误差
        """
        pass

    @abstractmethod
    def jacobian(self, x: np.ndarray, t: float = 0.0) -> np.ndarray:
        """
        雅可比矩阵（用于某些方法）
        :param x: 当前状态
        :param t: 当前时间
        """
        pass


class LinearSystem(System):
    """
    线性系统: dx/dt = A @ x
    例如: dx/dt = -k x (衰减系统)
    或者更一般的线性系统
    """

    def __init__(self, A: Optional[np.ndarray] = None, name: str = "LinearSystem"):
        if A is None:
            A = np.array([[-1.0]])
        super().__init__(name=name, state_dim=A.shape[0])
        self.A = A.astype(np.float64)

    def __call__(self, x: np.ndarray, t: float = 0.0) -> np.ndarray:
        return self.A @ x

    def exact_solution(self, x0: np.ndarray, t: float) -> np.ndarray:
        from scipy.linalg import expm

        return expm(self.A * t) @ x0

    def jacobian(self, x: np.ndarray, t: float = 0.0) -> np.ndarray:
        return self.A


class NonlinearSystem(System):
    """
    非线性系统示例
    例如: dx/dt = x * (1 - x) (逻辑增长)
    """

    def __init__(self, name: str = "LogisticSystem"):
        super().__init__(name=name, state_dim=1)

    def __call__(self, x: np.ndarray, t: float = 0.0) -> np.ndarray:
        return x * (1 - x)

    def exact_solution(self, x0: np.ndarray, t: float) -> np.ndarray:
        x0 = x0[0]
        if x0 == 0:
            return np.array([0.0])
        elif x0 == 1:
            return np.array([1.0])
        x = x0 / (x0 + (1 - x0) * np.exp(-t))
        return np.array([x])

    def jacobian(self, x: np.ndarray, t: float = 0.0) -> np.ndarray:
        return np.array([[1 - 2 * x[0]]])


class PendulumSystem(System):
    """
    单摆系统 (无摩擦)
    状态: [θ, dθ/dt]
    方程:
        dθ/dt = ω
        dω/dt = -g/L * sin(θ)
    """

    def __init__(self, g: float = 9.81, L: float = 1.0, name: str = "Pendulum"):
        super().__init__(name=name, state_dim=2)
        self.g = g
        self.L = L

    def __call__(self, x: np.ndarray, t: float = 0.0) -> np.ndarray:
        theta, omega = x[0], x[1]
        return np.array([omega, -self.g / self.L * np.sin(theta)])

    def exact_solution(self, x0: np.ndarray, t: float) -> np.ndarray:
        from scipy.integrate import odeint

        def f(x, t_val):
            return self.__call__(np.array(x), t_val)

        result = odeint(f, x0, [0, t])
        return result[-1]

    def jacobian(self, x: np.ndarray, t: float = 0.0) -> np.ndarray:
        theta, omega = x[0], x[1]
        return np.array([
            [0, 1],
            [-self.g / self.L * np.cos(theta), 0]
        ])


class VanDerPolSystem(System):
    """
    范德波尔振荡器
    状态: [x, dx/dt]
    方程:
        dx/dt = y
        dy/dt = μ * (1 - x²) * y - x
    """

    def __init__(self, mu: float = 1.0, name: str = "VanDerPol"):
        super().__init__(name=name, state_dim=2)
        self.mu = mu

    def __call__(self, x: np.ndarray, t: float = 0.0) -> np.ndarray:
        x1, x2 = x[0], x[1]
        return np.array([x2, self.mu * (1 - x1 ** 2) * x2 - x1])

    def exact_solution(self, x0: np.ndarray, t: float) -> np.ndarray:
        from scipy.integrate import odeint

        def f(x, t_val):
            return self.__call__(np.array(x), t_val)

        result = odeint(f, x0, [0, t])
        return result[-1]

    def jacobian(self, x: np.ndarray, t: float = 0.0) -> np.ndarray:
        x1, x2 = x[0], x[1]
        return np.array([
            [0, 1],
            [-2 * self.mu * x1 * x2 - 1, self.mu * (1 - x1 ** 2)]
        ])


class LorenzSystem(System):
    """
    洛伦兹系统 (混沌系统)
    状态: [x, y, z]
    方程:
        dx/dt = σ * (y - x)
        dy/dt = x * (ρ - z) - y
        dz/dt = x * y - β * z
    """

    def __init__(self, sigma: float = 10.0, rho: float = 28.0, beta: float = 8.0 / 3.0, name: str = "Lorenz"):
        super().__init__(name=name, state_dim=3)
        self.sigma = sigma
        self.rho = rho
        self.beta = beta

    def __call__(self, x: np.ndarray, t: float = 0.0) -> np.ndarray:
        x1, x2, x3 = x[0], x[1], x[2]
        return np.array([
            self.sigma * (x2 - x1),
            x1 * (self.rho - x3) - x2,
            x1 * x2 - self.beta * x3
        ])

    def exact_solution(self, x0: np.ndarray, t: float) -> np.ndarray:
        from scipy.integrate import odeint

        def f(x, t_val):
            return self.__call__(np.array(x), t_val)

        result = odeint(f, x0, [0, t])
        return result[-1]

    def jacobian(self, x: np.ndarray, t: float = 0.0) -> np.ndarray:
        x1, x2, x3 = x[0], x[1], x[2]
        return np.array([
            [-self.sigma, self.sigma, 0],
            [self.rho - x3, -1, -x1],
            [x2, x1, -self.beta]
        ])


class LotkaVolterraSystem(System):
    """
    洛特卡-沃尔泰拉捕食者-猎物模型
    状态: [猎物数量, 捕食者数量]
    方程:
        dx/dt = α * x - β * x * y
        dy/dt = δ * x * y - γ * y
    """

    def __init__(self, alpha: float = 1.0, beta: float = 1.0, 
                 delta: float = 1.0, gamma: float = 1.0, name: str = "LotkaVolterra"):
        super().__init__(name=name, state_dim=2)
        self.alpha = alpha
        self.beta = beta
        self.delta = delta
        self.gamma = gamma

    def __call__(self, x: np.ndarray, t: float = 0.0) -> np.ndarray:
        x1, x2 = x[0], x[1]
        return np.array([
            self.alpha * x1 - self.beta * x1 * x2,
            self.delta * x1 * x2 - self.gamma * x2
        ])

    def exact_solution(self, x0: np.ndarray, t: float) -> np.ndarray:
        from scipy.integrate import odeint

        def f(x, t_val):
            return self.__call__(np.array(x), t_val)

        result = odeint(f, x0, [0, t])
        return result[-1]

    def jacobian(self, x: np.ndarray, t: float = 0.0) -> np.ndarray:
        x1, x2 = x[0], x[1]
        return np.array([
            [self.alpha - self.beta * x2, -self.beta * x1],
            [self.delta * x2, self.delta * x1 - self.gamma]
        ])


class DuffingSystem(System):
    """
    达芬振荡器 (非自治系统)
    状态: [x, dx/dt]
    方程:
        dx/dt = y
        dy/dt = -δ * y - α * x - β * x³ + γ * cos(ω * t)
    
    这是一个非自治系统，f 显式依赖于时间 t
    """

    def __init__(self, alpha: float = -1.0, beta: float = 1.0, delta: float = 0.3,
                 gamma: float = 0.37, omega: float = 1.2, name: str = "Duffing"):
        super().__init__(name=name, state_dim=2)
        self.alpha = alpha
        self.beta = beta
        self.delta = delta
        self.gamma = gamma
        self.omega = omega

    def __call__(self, x: np.ndarray, t: float = 0.0) -> np.ndarray:
        """
        非自治系统：f 显式依赖于时间 t
        """
        x1, x2 = x[0], x[1]
        return np.array([
            x2,
            -self.delta * x2 - self.alpha * x1 - self.beta * x1 ** 3 + 
            self.gamma * np.cos(self.omega * t)
        ])

    def exact_solution(self, x0: np.ndarray, t: float) -> np.ndarray:
        from scipy.integrate import odeint

        def f(x, t_val):
            return self.__call__(np.array(x), t_val)

        result = odeint(f, x0, [0, t])
        return result[-1]

    def jacobian(self, x: np.ndarray, t: float = 0.0) -> np.ndarray:
        """
        注意：雅可比矩阵不包含对 t 的导数，只包含对 x 的导数
        """
        x1, x2 = x[0], x[1]
        return np.array([
            [0, 1],
            [-self.alpha - 3 * self.beta * x1 ** 2, -self.delta]
        ])


class RosslerSystem(System):
    """
    洛伦兹系统的变种 - 罗斯勒系统
    状态: [x, y, z]
    方程:
        dx/dt = -y - z
        dy/dt = x + a * y
        dz/dt = b + z * (x - c)
    """

    def __init__(self, a: float = 0.2, b: float = 0.2, c: float = 5.7, name: str = "Rossler"):
        super().__init__(name=name, state_dim=3)
        self.a = a
        self.b = b
        self.c = c

    def __call__(self, x: np.ndarray, t: float = 0.0) -> np.ndarray:
        x1, x2, x3 = x[0], x[1], x[2]
        return np.array([
            -x2 - x3,
            x1 + self.a * x2,
            self.b + x3 * (x1 - self.c)
        ])

    def exact_solution(self, x0: np.ndarray, t: float) -> np.ndarray:
        from scipy.integrate import odeint

        def f(x, t_val):
            return self.__call__(np.array(x), t_val)

        result = odeint(f, x0, [0, t])
        return result[-1]

    def jacobian(self, x: np.ndarray, t: float = 0.0) -> np.ndarray:
        x1, x2, x3 = x[0], x[1], x[2]
        return np.array([
            [0, -1, -1],
            [1, self.a, 0],
            [x3, 0, x1 - self.c]
        ])
