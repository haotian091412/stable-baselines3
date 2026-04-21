import numpy as np
from typing import Tuple, Dict, Optional


class DPSolver:
    """
    动态规划求解器
    使用值迭代(Valute Iteration)求解最优策略
    支持1D和2D离散化的状态空间
    """
    
    def __init__(
        self,
        dimension: int = 1,
        start: np.ndarray = None,
        goal: np.ndarray = None,
        noise_scale: float = 0.1,
        step_size: float = 1.0,
        reward_goal: float = 10.0,
        reward_step: float = -0.1,
        reward_out_of_bounds: float = -5.0,
        bounds: Tuple[float, float] = (-10.0, 10.0),
        goal_threshold: float = 0.5,
        gamma: float = 0.99,
        grid_size: int = 41,
    ):
        """
        初始化DP求解器
        
        参数:
            dimension: 空间维度，1或2
            start: 起点坐标
            goal: 目标点坐标
            noise_scale: Gaussian噪声标准差
            step_size: 每步移动的距离
            reward_goal: 到达目标的奖励
            reward_step: 每步的惩罚
            reward_out_of_bounds: 超出边界的惩罚
            bounds: 空间边界
            goal_threshold: 到达目标的阈值距离
            gamma: 折扣因子
            grid_size: 状态空间离散化的网格大小
        """
        self.dimension = dimension
        self.start = start if start is not None else np.zeros(dimension)
        self.goal = goal if goal is not None else (np.array([5.0]) if dimension == 1 else np.array([5.0, 0.0]))
        self.noise_scale = noise_scale
        self.step_size = step_size
        self.reward_goal = reward_goal
        self.reward_step = reward_step
        self.reward_out_of_bounds = reward_out_of_bounds
        self.bounds = bounds
        self.goal_threshold = goal_threshold
        self.gamma = gamma
        self.grid_size = grid_size
        
        self._discretize_state_space()
        
        self.value_function = None
        self.policy = None
    
    def _discretize_state_space(self):
        """离散化状态空间"""
        self.grid_points = np.linspace(self.bounds[0], self.bounds[1], self.grid_size)
        self.grid_step = self.grid_points[1] - self.grid_points[0]
        
        if self.dimension == 1:
            self.num_states = self.grid_size
            self.goal_idx = self._get_state_index(self.goal)
        else:
            self.num_states = self.grid_size * self.grid_size
            goal_idx_2d = self._get_2d_index(self.goal)
            self.goal_idx = goal_idx_2d[0] * self.grid_size + goal_idx_2d[1]
    
    def _get_state_index(self, state: np.ndarray) -> int:
        """将连续状态转换为离散索引（1D）"""
        clipped = np.clip(state, self.bounds[0], self.bounds[1])
        idx = int(np.round((clipped[0] - self.bounds[0]) / self.grid_step))
        return np.clip(idx, 0, self.grid_size - 1)
    
    def _get_2d_index(self, state: np.ndarray) -> Tuple[int, int]:
        """将连续状态转换为2D网格索引"""
        clipped = np.clip(state, self.bounds[0], self.bounds[1])
        x_idx = int(np.round((clipped[0] - self.bounds[0]) / self.grid_step))
        y_idx = int(np.round((clipped[1] - self.bounds[0]) / self.grid_step))
        return (np.clip(x_idx, 0, self.grid_size - 1), 
                np.clip(y_idx, 0, self.grid_size - 1))
    
    def _index_to_state_1d(self, idx: int) -> float:
        """将1D索引转换为连续状态"""
        return self.bounds[0] + idx * self.grid_step
    
    def _index_to_state_2d(self, idx: int) -> Tuple[float, float]:
        """将扁平索引转换为2D连续状态"""
        x_idx = idx // self.grid_size
        y_idx = idx % self.grid_size
        return (self.bounds[0] + x_idx * self.grid_step,
                self.bounds[0] + y_idx * self.grid_step)
    
    def _get_transition_prob_1d(self, state_idx: int, action: int) -> Dict[int, float]:
        """
        计算1D状态下的转移概率
        使用Gaussian噪声的离散近似
        """
        state_val = self._index_to_state_1d(state_idx)
        
        if action == 0:
            mean = state_val - self.step_size
        else:
            mean = state_val + self.step_size
        
        transitions = {}
        num_std = 3
        for offset in range(-num_std, num_std + 1):
            next_idx = state_idx + offset + (action * 2 - 1)
            next_idx = np.clip(next_idx, 0, self.grid_size - 1)
            next_val = self._index_to_state_1d(int(next_idx))
            
            if self.noise_scale > 0:
                z = (next_val - mean) / self.noise_scale
                prob = np.exp(-0.5 * z**2) / (np.sqrt(2 * np.pi) * self.noise_scale) * self.grid_step
            else:
                prob = 1.0 if next_idx == state_idx + (action * 2 - 1) else 0.0
            
            if prob > 1e-6:
                transitions[int(next_idx)] = transitions.get(int(next_idx), 0) + prob
        
        if transitions:
            total = sum(transitions.values())
            transitions = {k: v / total for k, v in transitions.items()}
        
        return transitions
    
    def _get_transition_prob_2d(self, state_idx: int, action: int) -> Dict[int, float]:
        """
        计算2D状态下的转移概率
        """
        x_idx = state_idx // self.grid_size
        y_idx = state_idx % self.grid_size
        
        dx, dy = 0, 0
        if action == 0:
            dx = -1
        elif action == 1:
            dx = 1
        elif action == 2:
            dy = -1
        else:
            dy = 1
        
        transitions = {}
        num_std = 2
        
        for noise_x in range(-num_std, num_std + 1):
            for noise_y in range(-num_std, num_std + 1):
                next_x = np.clip(x_idx + dx + noise_x, 0, self.grid_size - 1)
                next_y = np.clip(y_idx + dy + noise_y, 0, self.grid_size - 1)
                next_idx = int(next_x * self.grid_size + next_y)
                
                if self.noise_scale > 0:
                    z_x = (noise_x * self.grid_step) / self.noise_scale
                    z_y = (noise_y * self.grid_step) / self.noise_scale
                    prob_x = np.exp(-0.5 * z_x**2) / (np.sqrt(2 * np.pi) * self.noise_scale) * self.grid_step
                    prob_y = np.exp(-0.5 * z_y**2) / (np.sqrt(2 * np.pi) * self.noise_scale) * self.grid_step
                    prob = prob_x * prob_y
                else:
                    prob = 1.0 if (noise_x == 0 and noise_y == 0) else 0.0
                
                if prob > 1e-6:
                    transitions[next_idx] = transitions.get(next_idx, 0) + prob
        
        if transitions:
            total = sum(transitions.values())
            transitions = {k: v / total for k, v in transitions.items()}
        
        return transitions
    
    def _get_reward(self, state_idx: int) -> float:
        """计算给定状态的奖励"""
        if self.dimension == 1:
            state_val = np.array([self._index_to_state_1d(state_idx)])
        else:
            x, y = self._index_to_state_2d(state_idx)
            state_val = np.array([x, y])
        
        distance = np.linalg.norm(state_val - self.goal)
        
        out_of_bounds = (np.any(state_val <= self.bounds[0] + 1e-6) or 
                         np.any(state_val >= self.bounds[1] - 1e-6))
        
        if distance <= self.goal_threshold:
            return self.reward_goal
        elif out_of_bounds:
            return self.reward_out_of_bounds
        else:
            return self.reward_step
    
    def _is_terminal(self, state_idx: int) -> bool:
        """检查状态是否为终止状态"""
        if self.dimension == 1:
            state_val = np.array([self._index_to_state_1d(state_idx)])
        else:
            x, y = self._index_to_state_2d(state_idx)
            state_val = np.array([x, y])
        
        distance = np.linalg.norm(state_val - self.goal)
        out_of_bounds = (np.any(state_val <= self.bounds[0] + 1e-6) or 
                         np.any(state_val >= self.bounds[1] - 1e-6))
        
        return distance <= self.goal_threshold or out_of_bounds
    
    def value_iteration(self, tol: float = 1e-6, max_iterations: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
        """
        值迭代算法求解最优价值函数和策略
        
        参数:
            tol: 收敛阈值
            max_iterations: 最大迭代次数
            
        返回:
            value_function: 最优价值函数
            policy: 最优策略
        """
        if self.dimension == 1:
            num_actions = 2
        else:
            num_actions = 4
        
        V = np.zeros(self.num_states)
        
        for iteration in range(max_iterations):
            V_prev = V.copy()
            
            for s in range(self.num_states):
                if self._is_terminal(s):
                    V[s] = self._get_reward(s)
                    continue
                
                q_values = []
                for a in range(num_actions):
                    if self.dimension == 1:
                        transitions = self._get_transition_prob_1d(s, a)
                    else:
                        transitions = self._get_transition_prob_2d(s, a)
                    
                    q = 0.0
                    for next_s, prob in transitions.items():
                        r = self._get_reward(next_s) if self._is_terminal(next_s) else self.reward_step
                        q += prob * (r + self.gamma * V_prev[next_s])
                    
                    q_values.append(q)
                
                V[s] = max(q_values)
            
            delta = np.max(np.abs(V - V_prev))
            if delta < tol:
                break
        
        self.value_function = V
        
        policy = np.zeros(self.num_states, dtype=int)
        for s in range(self.num_states):
            if self._is_terminal(s):
                policy[s] = 0
                continue
            
            q_values = []
            for a in range(num_actions):
                if self.dimension == 1:
                    transitions = self._get_transition_prob_1d(s, a)
                else:
                    transitions = self._get_transition_prob_2d(s, a)
                
                q = 0.0
                for next_s, prob in transitions.items():
                    r = self._get_reward(next_s) if self._is_terminal(next_s) else self.reward_step
                    q += prob * (r + self.gamma * self.value_function[next_s])
                
                q_values.append(q)
            
            policy[s] = np.argmax(q_values)
        
        self.policy = policy
        
        return self.value_function, self.policy
    
    def get_action(self, state: np.ndarray) -> int:
        """根据最优策略获取动作"""
        if self.policy is None:
            raise ValueError("请先运行value_iteration()求解策略")
        
        if self.dimension == 1:
            idx = self._get_state_index(state)
        else:
            x_idx, y_idx = self._get_2d_index(state)
            idx = x_idx * self.grid_size + y_idx
        
        return int(self.policy[idx])
    
    def get_policy_grid(self) -> Dict:
        """获取策略网格数据，用于可视化"""
        if self.policy is None:
            raise ValueError("请先运行value_iteration()求解策略")
        
        result = {
            "dimension": self.dimension,
            "grid_size": self.grid_size,
            "bounds": self.bounds,
            "goal": self.goal.tolist(),
            "start": self.start.tolist(),
        }
        
        if self.dimension == 1:
            result["x"] = [self._index_to_state_1d(i) for i in range(self.grid_size)]
            result["policy"] = self.policy.tolist()
            result["value_function"] = self.value_function.tolist()
        else:
            X, Y = np.meshgrid(
                [self._index_to_state_2d(i * self.grid_size)[0] for i in range(self.grid_size)],
                [self._index_to_state_2d(i)[1] for i in range(self.grid_size)]
            )
            result["X"] = X.tolist()
            result["Y"] = Y.tolist()
            result["policy"] = self.policy.reshape(self.grid_size, self.grid_size).tolist()
            result["value_function"] = self.value_function.reshape(self.grid_size, self.grid_size).tolist()
        
        return result
    
    def compare_with_policy(self, other_policy_func, num_samples: int = 100) -> Dict:
        """
        比较当前DP最优策略与另一个策略的差异
        
        参数:
            other_policy_func: 接收状态返回动作的函数
            num_samples: 采样的状态数量
            
        返回:
            包含差异统计的字典
        """
        if self.policy is None:
            raise ValueError("请先运行value_iteration()求解策略")
        
        np.random.seed(42)
        differences = []
        states = []
        dp_actions = []
        other_actions = []
        
        for _ in range(num_samples):
            state = np.random.uniform(
                self.bounds[0] + 0.5,
                self.bounds[1] - 0.5,
                size=self.dimension
            ).astype(np.float32)
            
            if self.dimension == 1:
                idx = self._get_state_index(state)
            else:
                x_idx, y_idx = self._get_2d_index(state)
                idx = x_idx * self.grid_size + y_idx
            
            if self._is_terminal(idx):
                continue
            
            dp_action = int(self.policy[idx])
            other_action = int(other_policy_func(state))
            
            states.append(state.tolist())
            dp_actions.append(dp_action)
            other_actions.append(other_action)
            differences.append(1 if dp_action != other_action else 0)
        
        if len(differences) == 0:
            return {"error": "No valid states sampled"}
        
        agreement_rate = 1.0 - np.mean(differences)
        
        return {
            "num_samples": len(differences),
            "agreement_rate": float(agreement_rate),
            "states": states,
            "dp_actions": dp_actions,
            "other_actions": other_actions,
            "differences": differences,
        }
