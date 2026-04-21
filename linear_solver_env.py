import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Tuple, Optional, Dict, Any


class LinearSolverEnv(gym.Env):
    """
    用于加速线性方程组 Ax = b 迭代求解的强化学习环境。
    使用 Jacobi 或 Gauss-Seidel 方法作为基础迭代，通过 RL 动态调整 relaxation 参数 ω。
    
    State: [当前残差 ||r||, 最近k步残差变化率, 当前迭代步数]
    Action: 调整 relaxation 参数 ω ∈ [0.5, 2.0]
    Reward: 残差下降速度 + 收敛奖励 - 发散惩罚
    """
    
    metadata = {"render_modes": ["human"]}
    
    def __init__(
        self,
        matrix_size: int = 10,
        method: str = "jacobi",
        max_iterations: int = 1000,
        tolerance: float = 1e-6,
        history_length: int = 5,
        omega_min: float = 0.5,
        omega_max: float = 2.0,
        matrix_type: str = "random_spd",
        condition_number: float = 10.0,
    ):
        """
        初始化线性求解器环境。
        
        Args:
            matrix_size: 矩阵 A 的大小 n x n
            method: 基础迭代方法，可选 "jacobi" 或 "gauss_seidel"
            max_iterations: 最大迭代次数
            tolerance: 收敛判定残差阈值
            history_length: 状态中保留的残差历史步数
            omega_min: ω 的最小值
            omega_max: ω 的最大值
            matrix_type: 矩阵类型，可选 "random_spd", "diag_dominant", "poisson"
            condition_number: 矩阵条件数（用于生成矩阵时控制）
        """
        super(LinearSolverEnv, self).__init__()
        
        self.matrix_size = matrix_size
        self.method = method.lower()
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.history_length = history_length
        self.omega_min = omega_min
        self.omega_max = omega_max
        self.matrix_type = matrix_type
        self.condition_number = condition_number
        
        assert self.method in ["jacobi", "gauss_seidel"], \
            f"method 必须是 'jacobi' 或 'gauss_seidel'，得到 {self.method}"
        
        self.action_space = spaces.Box(
            low=omega_min,
            high=omega_max,
            shape=(1,),
            dtype=np.float32
        )
        
        state_dim = 2 + history_length
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(state_dim,),
            dtype=np.float32
        )
        
        self.A = None
        self.b = None
        self.x = None
        self.x_true = None
        self.residual_history = None
        self.iteration = 0
        self.current_residual = None
        self.best_residual = None
        
        self._generate_problem()
    
    def _generate_problem(self):
        """生成线性方程组 Ax = b"""
        np.random.seed(None)
        
        if self.matrix_type == "random_spd":
            A = np.random.randn(self.matrix_size, self.matrix_size)
            A = A @ A.T + self.condition_number * np.eye(self.matrix_size)
            eigenvalues = np.linalg.eigvalsh(A)
            scale = eigenvalues[-1] / self.condition_number
            A = A / scale
            
        elif self.matrix_type == "diag_dominant":
            A = np.random.randn(self.matrix_size, self.matrix_size)
            for i in range(self.matrix_size):
                row_sum = np.sum(np.abs(A[i])) - np.abs(A[i, i])
                A[i, i] = row_sum + self.condition_number
                
        elif self.matrix_type == "poisson":
            A = np.zeros((self.matrix_size, self.matrix_size))
            h = 1.0 / (self.matrix_size + 1)
            for i in range(self.matrix_size):
                A[i, i] = 2.0 / h
                if i > 0:
                    A[i, i-1] = -1.0 / h
                if i < self.matrix_size - 1:
                    A[i, i+1] = -1.0 / h
        else:
            raise ValueError(f"未知的矩阵类型: {self.matrix_type}")
        
        self.x_true = np.random.randn(self.matrix_size)
        self.b = A @ self.x_true
        self.A = A
    
    def _compute_residual(self, x: np.ndarray) -> float:
        """计算残差 ||Ax - b||_2"""
        r = self.A @ x - self.b
        return np.linalg.norm(r, 2)
    
    def _jacobi_step(self, x: np.ndarray, omega: float) -> np.ndarray:
        """执行一步 Jacobi 迭代（带 relaxation）"""
        D = np.diag(self.A)
        x_new = x.copy()
        for i in range(self.matrix_size):
            s = 0.0
            for j in range(self.matrix_size):
                if j != i:
                    s += self.A[i, j] * x[j]
            x_new[i] = (1 - omega) * x[i] + omega * (self.b[i] - s) / D[i]
        return x_new
    
    def _gauss_seidel_step(self, x: np.ndarray, omega: float) -> np.ndarray:
        """执行一步 Gauss-Seidel 迭代（带 relaxation）"""
        D = np.diag(self.A)
        x_new = x.copy()
        for i in range(self.matrix_size):
            s = 0.0
            for j in range(i):
                s += self.A[i, j] * x_new[j]
            for j in range(i + 1, self.matrix_size):
                s += self.A[i, j] * x[j]
            x_new[i] = (1 - omega) * x[i] + omega * (self.b[i] - s) / D[i]
        return x_new
    
    def _step_iteration(self, x: np.ndarray, omega: float) -> np.ndarray:
        """根据选择的方法执行一步迭代"""
        if self.method == "jacobi":
            return self._jacobi_step(x, omega)
        else:
            return self._gauss_seidel_step(x, omega)
    
    def _get_state(self) -> np.ndarray:
        """获取当前状态"""
        residual_norm = np.log10(self.current_residual + 1e-15)
        
        residual_changes = []
        for i in range(self.history_length):
            if i < len(self.residual_history) - 1:
                prev_res = self.residual_history[-(i + 2)]
                curr_res = self.residual_history[-(i + 1)]
                change = np.log10(curr_res) - np.log10(prev_res)
                residual_changes.append(change)
            else:
                residual_changes.append(0.0)
        
        iter_norm = self.iteration / self.max_iterations
        
        state = np.array(
            [residual_norm, iter_norm] + residual_changes,
            dtype=np.float32
        )
        return state
    
    def _compute_reward(self, prev_residual: float, new_residual: float) -> float:
        """
        计算奖励函数。
        
        奖励设计：
        1. 残差下降速度：log(prev_res / new_res)
        2. 收敛奖励：残差小于 tolerance 时给予大额奖励
        3. 发散惩罚：残差增大时给予惩罚
        """
        residual_ratio = prev_residual / (new_residual + 1e-15)
        reward = np.log(residual_ratio + 1e-10)
        
        if new_residual < self.tolerance:
            reward += 100.0
        
        if new_residual > prev_residual * 2.0:
            reward -= 10.0
        
        return reward
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        执行一步 RL 交互 (Gymnasium API)。
        
        Args:
            action: 包含 ω 值的数组，shape=(1,)
            
        Returns:
            state: 下一个状态
            reward: 获得的奖励
            terminated: 是否因收敛/发散而终止
            truncated: 是否因达到最大迭代次数而截断
            info: 额外信息字典
        """
        omega = np.clip(action[0], self.omega_min, self.omega_max)
        
        prev_residual = self.current_residual
        
        self.x = self._step_iteration(self.x, omega)
        
        self.current_residual = self._compute_residual(self.x)
        self.residual_history.append(self.current_residual)
        self.iteration += 1
        
        reward = self._compute_reward(prev_residual, self.current_residual)
        
        if self.current_residual < self.best_residual:
            self.best_residual = self.current_residual
        
        terminated = False
        truncated = False
        
        if self.current_residual < self.tolerance:
            terminated = True
        elif self.current_residual > 1e10:
            terminated = True
            reward -= 50.0
        elif self.iteration >= self.max_iterations:
            truncated = True
        
        state = self._get_state()
        
        info = {
            "iteration": self.iteration,
            "residual": self.current_residual,
            "omega": omega,
            "best_residual": self.best_residual,
            "converged": self.current_residual < self.tolerance,
        }
        
        return state, reward, terminated, truncated, info
    
    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        重置环境到初始状态 (Gymnasium API)。
        
        Args:
            seed: 随机种子
            options: 额外选项
            
        Returns:
            state: 初始状态
            info: 额外信息字典
        """
        super().reset(seed=seed)
        
        self._generate_problem()
        
        self.x = np.zeros(self.matrix_size)
        self.iteration = 0
        self.current_residual = self._compute_residual(self.x)
        self.residual_history = [self.current_residual]
        self.best_residual = self.current_residual
        
        state = self._get_state()
        
        info = {
            "initial_residual": self.current_residual,
            "matrix_condition": np.linalg.cond(self.A),
        }
        
        return state, info
    
    def render(self, mode: str = "human"):
        """渲染当前状态"""
        print(f"Iteration: {self.iteration}, Residual: {self.current_residual:.2e}")
    
    def get_optimal_omega(self) -> float:
        """
        计算理论上的最优 ω 值（适用于 Jacobi 方法的对称正定矩阵）。
        对于 Gauss-Seidel，最优 ω = 2/(1 + sqrt(1 - rho^2))，其中 rho 是 Jacobi 迭代矩阵的谱半径。
        
        Returns:
            理论最优 ω 值
        """
        D = np.diag(np.diag(self.A))
        D_inv = np.linalg.inv(D)
        L_U = self.A - D
        
        B_J = -D_inv @ L_U
        eigenvalues = np.linalg.eigvals(B_J)
        rho = max(abs(eigenvalues))
        
        if rho >= 1.0:
            return 1.0
        
        omega_opt = 2.0 / (1.0 + np.sqrt(1.0 - rho ** 2))
        
        omega_opt = np.clip(omega_opt, self.omega_min, self.omega_max)
        
        return float(omega_opt)
    
    def solve_with_fixed_omega(self, omega: float, max_iter: Optional[int] = None) -> Tuple[np.ndarray, list]:
        """
        使用固定 ω 求解方程组（用于对比实验）。
        
        Args:
            omega: 固定的 relaxation 参数
            max_iter: 最大迭代次数（覆盖默认值）
            
        Returns:
            x: 求解结果
            residuals: 每步的残差列表
        """
        x = np.zeros(self.matrix_size)
        residuals = [self._compute_residual(x)]
        max_iter = max_iter if max_iter else self.max_iterations
        
        for _ in range(max_iter):
            x = self._step_iteration(x, omega)
            residuals.append(self._compute_residual(x))
            
            if residuals[-1] < self.tolerance:
                break
        
        return x, residuals
