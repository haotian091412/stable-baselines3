import numpy as np
from typing import Tuple, Optional
from hjb_project.double_integrator_env import DoubleIntegratorEnv


class HJBSolver:
    """
    Hamilton-Jacobi-Bellman (HJB) 方程数值求解器
    
    【理论背景】
    
    连续时间 HJB 方程：
        0 = min_u [L(x, u) + ∇V(x) · f(x, u)]
    
    其中：
        - V(x) 是代价函数（cost-to-go）
        - L(x, u) 是运行代价
        - f(x, u) 是系统动态
        - ∇V(x) = [∂V/∂p, ∂V/∂v] 是价值函数的梯度
    
    对于双积分器系统：
        - 状态 x = [p, v]
        - 动态 f(x, u) = [v, u]
        - 运行代价 L(x, u) = Q·p² + R·u²
    
    【求解方法：时间离散化近似】
    
    由于直接求解连续时间 PDE 在数值上具有挑战性，我们使用时间离散化方法：
    
    连续时间 HJB 可以近似为离散时间 Bellman 方程：
        V(x) = min_u [L(x, u)·dt + V(f(x, u)·dt)]
    
    这可以通过价值迭代（Value Iteration）求解：
        V_{k+1}(x) = min_u [L(x, u)·dt + V_k(f(x, u)·dt)]
    
    当 dt → 0 且迭代次数 → ∞ 时，这个近似收敛到连续时间 HJB 的解。
    
    【另一种视角：策略迭代】
    
    我们也可以使用 Policy Iteration，它通常收敛更快：
        1. 策略评估：对于固定策略 π，求解 V_π(x)
        2. 策略改进：π_{k+1}(x) = argmin_u [L(x, u)·dt + V_k(f(x, u)·dt)]
        3. 重复直到收敛
    
    【与真正连续时间 PDE 求解的关系】
    
    真正的连续时间 PDE 求解需要：
        1. 使用有限差分近似梯度 ∇V(x)
        2. 求解非线性 PDE: (∂V/∂p)·v - (1/(4·R))·(∂V/∂v)² + Q·p² = 0
        （这个 PDE 是通过解析最优控制 u* = -(1/(2·R))·∂V/∂v 代入得到的）
    
    但这种方法在数值上更具挑战性，需要：
        - 迎风差分（Upwind Differencing）确保稳定性
        - 伪时间步进求解演化方程
        - 仔细处理边界条件
    
    本实现使用时间离散化方法，因为它：
        1. 数值稳定
        2. 易于实现
        3. 对于小的 dt 是连续时间的良好近似
    """
    
    def __init__(
        self,
        env: DoubleIntegratorEnv,
        n_position: int = 100,
        n_velocity: int = 100,
        n_control: int = 50,
        dt: Optional[float] = None,
        discount_factor: float = 0.999,
        max_iterations: int = 1000,
        tolerance: float = 1e-5,
        verbose: bool = True,
    ):
        """
        初始化 HJB 求解器
        
        :param env: 双积分器环境
        :param n_position: 位置维度的离散化点数
        :param n_velocity: 速度维度的离散化点数
        :param n_control: 控制输入的离散化点数
        :param dt: 时间步长（如果为 None，则使用环境的 dt）
        :param discount_factor: 折扣因子（用于数值稳定性）
        :param max_iterations: 最大迭代次数
        :param tolerance: 收敛容差
        :param verbose: 是否打印进度信息
        """
        self.env = env
        self.n_position = n_position
        self.n_velocity = n_velocity
        self.n_control = n_control
        self.dt = dt if dt is not None else env.dt
        self.discount_factor = discount_factor
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.verbose = verbose
        
        # 状态空间边界
        self.p_min = -env.max_position
        self.p_max = env.max_position
        self.v_min = -env.max_velocity
        self.v_max = env.max_velocity
        
        # 离散化状态空间
        self.p_grid = np.linspace(self.p_min, self.p_max, n_position)
        self.v_grid = np.linspace(self.v_min, self.v_max, n_velocity)
        
        # 计算网格步长
        self.dp = self.p_grid[1] - self.p_grid[0]
        self.dv = self.v_grid[1] - self.v_grid[0]
        
        # 控制输入离散化
        self.u_grid = np.linspace(-env.max_control, env.max_control, n_control)
        
        # 初始化价值函数和策略
        self.V = None  # 代价函数（cost-to-go）
        self.policy = None  # 最优策略
        
        # 找到目标区域的网格点索引
        self._find_goal_indices()
        
        if self.verbose:
            print(f"HJB 求解器初始化:")
            print(f"  状态空间: 位置 ∈ [{self.p_min}, {self.p_max}], 速度 ∈ [{self.v_min}, {self.v_max}]")
            print(f"  网格: {self.n_position} × {self.n_velocity} = {self.n_position * self.n_velocity} 点")
            print(f"  网格步长: dp={self.dp:.4f}, dv={self.dv:.4f}")
            print(f"  时间步长: dt={self.dt:.4f}")
            print(f"  控制离散化: {self.n_control} 点")
            print(f"  目标区域网格点: {len(self.goal_indices)}")
    
    def _find_goal_indices(self):
        """找到目标区域（原点附近）的网格点索引"""
        self.goal_indices = []
        for i, p in enumerate(self.p_grid):
            for j, v in enumerate(self.v_grid):
                if abs(p) < self.env.goal_tolerance and abs(v) < self.env.goal_tolerance:
                    self.goal_indices.append((i, j))
    
    def solve(self, method: str = "value_iteration") -> Tuple[np.ndarray, np.ndarray]:
        """
        求解 HJB 方程（时间离散化近似）
        
        :param method: 求解方法，"value_iteration" 或 "policy_iteration"
        :return: (价值函数 V, 最优策略 policy)
        """
        if self.verbose:
            print("\n" + "=" * 60)
            print(f"开始求解 HJB 方程（时间离散化近似，方法: {method}）")
            print("=" * 60)
            print("\n理论背景:")
            print("  连续时间 HJB: 0 = min_u [L(x, u) + ∇V(x)·f(x, u)]")
            print("  时间离散化近似: V(x) ≈ min_u [L(x, u)·dt + V(f(x, u)·dt)]")
            print(f"  时间步长 dt={self.dt}")
            print("\n当 dt → 0 且迭代次数 → ∞ 时，这个近似收敛到连续时间解。")
        
        if method == "value_iteration":
            return self._value_iteration()
        elif method == "policy_iteration":
            return self._policy_iteration()
        else:
            raise ValueError(f"未知的求解方法: {method}")
    
    def _value_iteration(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        价值迭代算法
        
        更新规则：
            V_{k+1}(x) = min_u [L(x, u)·dt + γ·V_k(f(x, u)·dt)]
        
        其中：
            - L(x, u) = Q·p² + R·u² 是运行代价
            - f(x, u)·dt = [p + v·dt, v + u·dt] 是离散时间状态转移
            - γ 是折扣因子（用于数值稳定性）
        """
        if self.verbose:
            print("\n开始价值迭代...")
        
        # 初始化价值函数
        # 使用一个简单的二次函数作为初始估计
        p_mesh, v_mesh = np.meshgrid(self.p_grid, self.v_grid, indexing="ij")
        self.V = self.env.Q * p_mesh**2 + self.env.R * v_mesh**2
        
        # 设置目标区域的价值为 0
        for i, j in self.goal_indices:
            self.V[i, j] = 0.0
        
        # 初始化策略
        self.policy = np.zeros((self.n_position, self.n_velocity))
        
        for iteration in range(self.max_iterations):
            V_old = self.V.copy()
            
            # 对每个状态计算最优价值
            for i, p in enumerate(self.p_grid):
                for j, v in enumerate(self.v_grid):
                    # 检查是否在目标区域
                    if (i, j) in self.goal_indices:
                        self.V[i, j] = 0.0
                        self.policy[i, j] = 0.0
                        continue
                    
                    # 对每个控制输入计算价值
                    min_value = float("inf")
                    best_u = 0.0
                    
                    for u in self.u_grid:
                        # 计算下一状态（欧拉积分）
                        p_next = p + v * self.dt
                        v_next = v + u * self.dt
                        
                        # 限制在边界内
                        p_next = np.clip(p_next, self.p_min, self.p_max)
                        v_next = np.clip(v_next, self.v_min, self.v_max)
                        
                        # 计算运行代价 × dt
                        cost = (self.env.Q * p**2 + self.env.R * u**2) * self.dt
                        
                        # 双线性插值得到下一状态的价值
                        V_next = self._bilinear_interpolate(p_next, v_next, V_old)
                        
                        # 计算总价值（使用折扣因子确保数值稳定性）
                        total_value = cost + self.discount_factor * V_next
                        
                        if total_value < min_value:
                            min_value = total_value
                            best_u = u
                    
                    # 更新价值函数和策略
                    self.V[i, j] = min_value
                    self.policy[i, j] = best_u
            
            # 检查收敛
            max_diff = np.max(np.abs(self.V - V_old))
            
            if self.verbose and iteration % 10 == 0:
                print(f"迭代 {iteration}: 最大变化 = {max_diff:.6e}")
            
            if max_diff < self.tolerance:
                if self.verbose:
                    print(f"\n价值迭代在第 {iteration} 次迭代收敛，容差 = {self.tolerance}")
                break
        
        if self.verbose:
            print("\nHJB 方程求解完成！")
            print(f"价值函数范围: [{self.V.min():.4f}, {self.V.max():.4f}]")
            print(f"策略函数范围: [{self.policy.min():.4f}, {self.policy.max():.4f}]")
        
        return self.V, self.policy
    
    def _policy_iteration(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        策略迭代算法
        
        策略迭代包含两个步骤：
        1. 策略评估：对于当前策略 π，求解贝尔曼方程
           V_π(x) = L(x, π(x))·dt + γ·V_π(f(x, π(x))·dt)
        2. 策略改进：根据评估的价值函数改进策略
           π_{k+1}(x) = argmin_u [L(x, u)·dt + γ·V_k(f(x, u)·dt)]
        3. 重复直到收敛
        """
        if self.verbose:
            print("\n开始策略迭代...")
        
        # 初始化价值函数和策略
        p_mesh, v_mesh = np.meshgrid(self.p_grid, self.v_grid, indexing="ij")
        self.V = self.env.Q * p_mesh**2 + self.env.R * v_mesh**2
        
        # 设置目标区域的价值为 0
        for i, j in self.goal_indices:
            self.V[i, j] = 0.0
        
        # 初始策略：零控制
        self.policy = np.zeros((self.n_position, self.n_velocity))
        
        for iteration in range(self.max_iterations):
            policy_old = self.policy.copy()
            
            # 步骤 1: 策略评估
            if self.verbose:
                print(f"\n策略迭代 {iteration + 1}: 开始策略评估...")
            
            self._policy_evaluation()
            
            # 步骤 2: 策略改进
            if self.verbose:
                print("开始策略改进...")
            
            policy_stable = self._policy_improvement()
            
            # 检查收敛
            if policy_stable:
                if self.verbose:
                    print(f"\n策略迭代在第 {iteration + 1} 次迭代收敛！")
                break
        
        if self.verbose:
            print("\nHJB 方程求解完成！")
            print(f"价值函数范围: [{self.V.min():.4f}, {self.V.max():.4f}]")
            print(f"策略函数范围: [{self.policy.min():.4f}, {self.policy.max():.4f}]")
        
        return self.V, self.policy
    
    def _policy_evaluation(self):
        """
        策略评估：求解贝尔曼方程
        
        对于固定策略 π，我们需要求解：
            V(x) = L(x, π(x))·dt + γ·V(f(x, π(x))·dt)
        
        使用迭代方法求解（Gauss-Seidel）。
        """
        for eval_iter in range(500):  # 固定次数的策略评估
            V_old = self.V.copy()
            
            for i, p in enumerate(self.p_grid):
                for j, v in enumerate(self.v_grid):
                    # 跳过目标区域
                    if (i, j) in self.goal_indices:
                        self.V[i, j] = 0.0
                        continue
                    
                    # 使用当前策略
                    u = self.policy[i, j]
                    
                    # 计算下一状态
                    p_next = p + v * self.dt
                    v_next = v + u * self.dt
                    
                    p_next = np.clip(p_next, self.p_min, self.p_max)
                    v_next = np.clip(v_next, self.v_min, self.v_max)
                    
                    # 计算代价 × dt
                    cost = (self.env.Q * p**2 + self.env.R * u**2) * self.dt
                    
                    # 插值下一状态的价值
                    V_next = self._bilinear_interpolate(p_next, v_next, V_old)
                    
                    # 更新价值
                    self.V[i, j] = cost + self.discount_factor * V_next
            
            # 检查收敛
            max_diff = np.max(np.abs(self.V - V_old))
            
            if max_diff < self.tolerance * 0.1:
                break
    
    def _policy_improvement(self) -> bool:
        """
        策略改进：根据价值函数找到最优策略
        
        :return: 策略是否稳定（没有变化）
        """
        policy_stable = True
        
        for i, p in enumerate(self.p_grid):
            for j, v in enumerate(self.v_grid):
                # 跳过目标区域
                if (i, j) in self.goal_indices:
                    continue
                
                old_u = self.policy[i, j]
                
                # 找到使价值最小的控制输入
                min_value = float("inf")
                best_u = 0.0
                
                for u in self.u_grid:
                    p_next = p + v * self.dt
                    v_next = v + u * self.dt
                    
                    p_next = np.clip(p_next, self.p_min, self.p_max)
                    v_next = np.clip(v_next, self.v_min, self.v_max)
                    
                    cost = (self.env.Q * p**2 + self.env.R * u**2) * self.dt
                    V_next = self._bilinear_interpolate(p_next, v_next, self.V)
                    total_value = cost + self.discount_factor * V_next
                    
                    if total_value < min_value:
                        min_value = total_value
                        best_u = u
                
                self.policy[i, j] = best_u
                
                if abs(best_u - old_u) > 1e-6:
                    policy_stable = False
        
        return policy_stable
    
    def _bilinear_interpolate(self, p: float, v: float, V: np.ndarray) -> float:
        """
        双线性插值获取指定状态的价值
        
        :param p: 位置
        :param v: 速度
        :param V: 价值函数网格
        :return: 插值后的价值
        """
        # 找到最近的网格点索引
        i = np.clip(int((p - self.p_min) / self.dp), 0, self.n_position - 2)
        j = np.clip(int((v - self.v_min) / self.dv), 0, self.n_velocity - 2)
        
        # 计算插值权重
        alpha = (p - self.p_grid[i]) / self.dp
        beta = (v - self.v_grid[j]) / self.dv
        
        # 双线性插值
        V00 = V[i, j]
        V10 = V[i + 1, j]
        V01 = V[i, j + 1]
        V11 = V[i + 1, j + 1]
        
        V_interp = (1 - alpha) * (1 - beta) * V00 + \
                    alpha * (1 - beta) * V10 + \
                    (1 - alpha) * beta * V01 + \
                    alpha * beta * V11
        
        return V_interp
    
    def get_value(self, state: np.ndarray) -> float:
        """
        获取指定状态的代价函数值
        
        :param state: 状态 [p, v]
        :return: 代价函数值 V(x)
        """
        if self.V is None:
            raise RuntimeError("HJB 方程尚未求解，请先调用 solve() 方法")
        
        p, v = state
        
        # 检查是否在边界外
        p = np.clip(p, self.p_min, self.p_max)
        v = np.clip(v, self.v_min, self.v_max)
        
        return self._bilinear_interpolate(p, v, self.V)
    
    def get_optimal_control(self, state: np.ndarray) -> float:
        """
        获取指定状态的最优控制输入
        
        :param state: 状态 [p, v]
        :return: 最优控制输入 u*
        """
        if self.policy is None:
            raise RuntimeError("HJB 方程尚未求解，请先调用 solve() 方法")
        
        p, v = state
        
        # 检查是否在边界外
        p = np.clip(p, self.p_min, self.p_max)
        v = np.clip(v, self.v_min, self.v_max)
        
        # 使用双线性插值获取最优控制
        u = self._bilinear_interpolate(p, v, self.policy)
        
        # 限制在控制范围内
        u = np.clip(u, -self.env.max_control, self.env.max_control)
        
        return float(u)
    
    def simulate_trajectory(
        self, 
        initial_state: np.ndarray, 
        max_steps: int = 500
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        使用 HJB 最优策略模拟轨迹
        
        :param initial_state: 初始状态 [p0, v0]
        :param max_steps: 最大步数
        :return: (状态轨迹, 控制输入轨迹, 代价轨迹)
        """
        state = initial_state.copy()
        state_trajectory = [state.copy()]
        control_trajectory = []
        cost_trajectory = []
        
        for _ in range(max_steps):
            # 检查是否到达目标
            if (abs(state[0]) < self.env.goal_tolerance and 
                abs(state[1]) < self.env.goal_tolerance):
                break
            
            # 获取最优控制
            u = self.get_optimal_control(state)
            u = np.clip(u, -self.env.max_control, self.env.max_control)
            
            # 计算代价
            cost = self.env.Q * state[0]**2 + self.env.R * u**2
            
            # 更新状态（欧拉积分）
            p_next = state[0] + state[1] * self.env.dt
            v_next = state[1] + u * self.env.dt
            
            p_next = np.clip(p_next, -self.env.max_position, self.env.max_position)
            v_next = np.clip(v_next, -self.env.max_velocity, self.env.max_velocity)
            
            state = np.array([p_next, v_next], dtype=np.float32)
            
            # 记录轨迹
            state_trajectory.append(state.copy())
            control_trajectory.append(u)
            cost_trajectory.append(cost)
        
        return (
            np.array(state_trajectory),
            np.array(control_trajectory),
            np.array(cost_trajectory),
        )