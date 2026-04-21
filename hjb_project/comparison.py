import numpy as np
from typing import Dict, List, Tuple, Any, Optional
import torch as th
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.base_class import BaseAlgorithm

from hjb_project.double_integrator_env import DoubleIntegratorEnv
from hjb_project.hjb_solver import HJBSolver


class ComparisonAnalyzer:
    """
    对比分析器：用于比较 RL 策略和 HJB 最优解
    
    主要功能：
    1. 计算 policy 差异
    2. 计算 cost-to-go 差异
    3. 对比不同初始状态下的控制轨迹和状态轨迹
    """
    
    def __init__(
        self,
        env: DoubleIntegratorEnv,
        hjb_solver: HJBSolver,
        rl_model: Optional[BaseAlgorithm] = None,
        n_eval_states: int = 100,
    ):
        """
        初始化对比分析器
        
        :param env: 双积分器环境
        :param hjb_solver: HJB 求解器
        :param rl_model: 训练好的 RL 模型
        :param n_eval_states: 用于评估的状态数量
        """
        self.env = env
        self.hjb_solver = hjb_solver
        self.rl_model = rl_model
        self.n_eval_states = n_eval_states
        
        # 生成用于评估的状态点
        self.eval_states = self._generate_eval_states()
    
    def _generate_eval_states(self) -> np.ndarray:
        """
        生成用于评估的状态点
        
        在状态空间中均匀采样
        """
        states = []
        
        # 生成网格点
        n_p = int(np.sqrt(self.n_eval_states))
        n_v = self.n_eval_states // n_p
        
        p_grid = np.linspace(-self.env.max_position * 0.8, 
                              self.env.max_position * 0.8, n_p)
        v_grid = np.linspace(-self.env.max_velocity * 0.8, 
                              self.env.max_velocity * 0.8, n_v)
        
        for p in p_grid:
            for v in v_grid:
                # 跳过目标区域附近的点
                if abs(p) < self.env.goal_tolerance and abs(v) < self.env.goal_tolerance:
                    continue
                states.append([p, v])
        
        return np.array(states, dtype=np.float32)
    
    def set_rl_model(self, rl_model: BaseAlgorithm):
        """设置 RL 模型"""
        self.rl_model = rl_model
    
    def get_rl_policy(self, state: np.ndarray) -> float:
        """
        获取 RL 策略的控制输入
        
        :param state: 状态 [p, v]
        :return: 控制输入 u
        """
        if self.rl_model is None:
            raise RuntimeError("RL 模型尚未设置，请先调用 set_rl_model() 方法")
        
        # 使用 RL 模型预测动作
        action, _ = self.rl_model.predict(state, deterministic=True)
        return float(action[0])
    
    def get_rl_value(self, state: np.ndarray) -> float:
        """
        获取 RL 策略的价值函数估计
        
        :param state: 状态 [p, v]
        :return: 价值函数值（注意：RL 中的价值函数是奖励的期望，需要转换为代价）
        """
        if self.rl_model is None:
            raise RuntimeError("RL 模型尚未设置，请先调用 set_rl_model() 方法")
        
        # 将状态转换为张量
        state_tensor = th.tensor(state.reshape(1, -1), dtype=th.float32, 
                                   device=self.rl_model.device)
        
        # 获取价值函数估计
        with th.no_grad():
            if hasattr(self.rl_model, "actor") and hasattr(self.rl_model, "critic"):
                # SAC/TD3/DDPG 等 off-policy 算法
                # 使用 critic 网络估计 Q 值
                action, _ = self.rl_model.actor(state_tensor)
                q_values = self.rl_model.critic(state_tensor, action)
                value = float(q_values[0].min())
            elif hasattr(self.rl_model, "policy") and hasattr(self.rl_model.policy, "predict_values"):
                # PPO/A2C 等 on-policy 算法
                value = self.rl_model.policy.predict_values(state_tensor)
                value = float(value[0])
            else:
                # 默认使用策略网络的价值头
                value = 0.0
        
        # 注意：RL 中的价值函数通常是最大化奖励，而 HJB 中是最小化代价
        # 这里我们假设奖励是代价的负值，所以价值函数也需要取反
        return -value
    
    def compute_policy_difference(self) -> Dict[str, Any]:
        """
        计算 RL 策略和 HJB 最优策略之间的差异
        
        :return: 包含各种差异指标的字典
        """
        if self.rl_model is None:
            raise RuntimeError("RL 模型尚未设置")
        
        policy_diffs = []
        hjb_policies = []
        rl_policies = []
        
        for state in self.eval_states:
            # 获取 HJB 最优控制
            hjb_u = self.hjb_solver.get_optimal_control(state)
            hjb_u = np.clip(hjb_u, -self.env.max_control, self.env.max_control)
            
            # 获取 RL 策略控制
            rl_u = self.get_rl_policy(state)
            rl_u = np.clip(rl_u, -self.env.max_control, self.env.max_control)
            
            # 计算绝对差异
            diff = abs(hjb_u - rl_u)
            
            policy_diffs.append(diff)
            hjb_policies.append(hjb_u)
            rl_policies.append(rl_u)
        
        policy_diffs = np.array(policy_diffs)
        hjb_policies = np.array(hjb_policies)
        rl_policies = np.array(rl_policies)
        
        # 计算统计指标
        mean_diff = np.mean(policy_diffs)
        std_diff = np.std(policy_diffs)
        max_diff = np.max(policy_diffs)
        min_diff = np.min(policy_diffs)
        
        # 计算相对误差
        epsilon = 1e-8
        relative_errors = policy_diffs / (np.abs(hjb_policies) + epsilon)
        mean_relative_error = np.mean(relative_errors)
        
        return {
            "mean_absolute_difference": mean_diff,
            "std_absolute_difference": std_diff,
            "max_absolute_difference": max_diff,
            "min_absolute_difference": min_diff,
            "mean_relative_error": mean_relative_error,
            "policy_diffs": policy_diffs,
            "hjb_policies": hjb_policies,
            "rl_policies": rl_policies,
            "eval_states": self.eval_states,
        }
    
    def compute_value_difference(self) -> Dict[str, Any]:
        """
        计算 RL 价值函数和 HJB 代价函数之间的差异
        
        :return: 包含各种差异指标的字典
        """
        if self.rl_model is None:
            raise RuntimeError("RL 模型尚未设置")
        
        value_diffs = []
        hjb_values = []
        rl_values = []
        
        for state in self.eval_states:
            # 获取 HJB 代价函数值
            hjb_V = self.hjb_solver.get_value(state)
            
            # 获取 RL 价值函数值（已转换为代价）
            rl_V = self.get_rl_value(state)
            
            # 计算差异
            diff = abs(hjb_V - rl_V)
            
            value_diffs.append(diff)
            hjb_values.append(hjb_V)
            rl_values.append(rl_V)
        
        value_diffs = np.array(value_diffs)
        hjb_values = np.array(hjb_values)
        rl_values = np.array(rl_values)
        
        # 计算统计指标
        mean_diff = np.mean(value_diffs)
        std_diff = np.std(value_diffs)
        max_diff = np.max(value_diffs)
        min_diff = np.min(value_diffs)
        
        # 计算相对误差
        epsilon = 1e-8
        relative_errors = value_diffs / (np.abs(hjb_values) + epsilon)
        mean_relative_error = np.mean(relative_errors)
        
        return {
            "mean_absolute_difference": mean_diff,
            "std_absolute_difference": std_diff,
            "max_absolute_difference": max_diff,
            "min_absolute_difference": min_diff,
            "mean_relative_error": mean_relative_error,
            "value_diffs": value_diffs,
            "hjb_values": hjb_values,
            "rl_values": rl_values,
            "eval_states": self.eval_states,
        }
    
    def compare_trajectories(
        self,
        initial_states: List[np.ndarray],
        max_steps: int = 500,
    ) -> List[Dict[str, Any]]:
        """
        对比从不同初始状态出发的控制轨迹和状态轨迹
        
        :param initial_states: 初始状态列表
        :param max_steps: 最大步数
        :return: 每个初始状态的对比结果列表
        """
        results = []
        
        for initial_state in initial_states:
            # 1. 使用 HJB 最优策略模拟轨迹
            hjb_states, hjb_controls, hjb_costs = self.hjb_solver.simulate_trajectory(
                initial_state, max_steps
            )
            
            # 2. 使用 RL 策略模拟轨迹
            rl_states, rl_controls, rl_costs = self._simulate_rl_trajectory(
                initial_state, max_steps
            )
            
            # 3. 计算轨迹差异
            trajectory_diff = self._compute_trajectory_difference(
                hjb_states, rl_states, hjb_controls, rl_controls
            )
            
            # 4. 计算总代价
            total_hjb_cost = np.sum(hjb_costs)
            total_rl_cost = np.sum(rl_costs)
            
            results.append({
                "initial_state": initial_state,
                "hjb": {
                    "states": hjb_states,
                    "controls": hjb_controls,
                    "costs": hjb_costs,
                    "total_cost": total_hjb_cost,
                    "n_steps": len(hjb_states) - 1,
                },
                "rl": {
                    "states": rl_states,
                    "controls": rl_controls,
                    "costs": rl_costs,
                    "total_cost": total_rl_cost,
                    "n_steps": len(rl_states) - 1,
                },
                "difference": trajectory_diff,
                "cost_ratio": total_rl_cost / (total_hjb_cost + 1e-8),
            })
        
        return results
    
    def _simulate_rl_trajectory(
        self,
        initial_state: np.ndarray,
        max_steps: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        使用 RL 策略模拟轨迹
        
        :param initial_state: 初始状态
        :param max_steps: 最大步数
        :return: (状态轨迹, 控制输入轨迹, 代价轨迹)
        """
        if self.rl_model is None:
            raise RuntimeError("RL 模型尚未设置")
        
        state = initial_state.copy()
        state_trajectory = [state.copy()]
        control_trajectory = []
        cost_trajectory = []
        
        for _ in range(max_steps):
            # 检查是否到达目标
            if (abs(state[0]) < self.env.goal_tolerance and 
                abs(state[1]) < self.env.goal_tolerance):
                break
            
            # 获取 RL 控制
            u = self.get_rl_policy(state)
            u = np.clip(u, -self.env.max_control, self.env.max_control)
            
            # 计算代价
            cost = self.env.Q * state[0]**2 + self.env.R * u**2
            
            # 更新状态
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
    
    def _compute_trajectory_difference(
        self,
        hjb_states: np.ndarray,
        rl_states: np.ndarray,
        hjb_controls: np.ndarray,
        rl_controls: np.ndarray,
    ) -> Dict[str, float]:
        """
        计算两条轨迹之间的差异
        
        :param hjb_states: HJB 策略的状态轨迹
        :param rl_states: RL 策略的状态轨迹
        :param hjb_controls: HJB 策略的控制轨迹
        :param rl_controls: RL 策略的控制轨迹
        :return: 包含差异指标的字典
        """
        # 找到较短的轨迹长度
        min_len = min(len(hjb_states), len(rl_states))
        
        # 计算状态差异
        state_diffs = []
        for i in range(min_len):
            state_diff = np.linalg.norm(hjb_states[i] - rl_states[i])
            state_diffs.append(state_diff)
        
        # 计算控制差异
        control_diffs = []
        min_control_len = min(len(hjb_controls), len(rl_controls))
        for i in range(min_control_len):
            control_diff = abs(hjb_controls[i] - rl_controls[i])
            control_diffs.append(control_diff)
        
        state_diffs = np.array(state_diffs)
        control_diffs = np.array(control_diffs)
        
        return {
            "mean_state_difference": np.mean(state_diffs) if len(state_diffs) > 0 else 0.0,
            "max_state_difference": np.max(state_diffs) if len(state_diffs) > 0 else 0.0,
            "mean_control_difference": np.mean(control_diffs) if len(control_diffs) > 0 else 0.0,
            "max_control_difference": np.max(control_diffs) if len(control_diffs) > 0 else 0.0,
            "hjb_steps": len(hjb_states) - 1,
            "rl_steps": len(rl_states) - 1,
        }
    
    def generate_comprehensive_report(self) -> Dict[str, Any]:
        """
        生成综合对比报告
        
        :return: 包含所有对比结果的字典
        """
        # 计算策略差异
        policy_diff = self.compute_policy_difference()
        
        # 计算价值差异
        value_diff = self.compute_value_difference()
        
        # 定义几个典型的初始状态进行轨迹对比
        initial_states = [
            np.array([3.0, 0.0], dtype=np.float32),    # 正位置，零速度
            np.array([-3.0, 0.0], dtype=np.float32),   # 负位置，零速度
            np.array([0.0, 3.0], dtype=np.float32),    # 零位置，正速度
            np.array([2.0, 2.0], dtype=np.float32),    # 正位置，正速度
            np.array([-2.0, -2.0], dtype=np.float32),  # 负位置，负速度
        ]
        
        # 对比轨迹
        trajectory_comparison = self.compare_trajectories(initial_states)
        
        # 计算总代价的平均比率
        cost_ratios = [tc["cost_ratio"] for tc in trajectory_comparison]
        mean_cost_ratio = np.mean(cost_ratios)
        
        return {
            "policy_comparison": policy_diff,
            "value_comparison": value_diff,
            "trajectory_comparison": trajectory_comparison,
            "summary": {
                "mean_policy_absolute_diff": policy_diff["mean_absolute_difference"],
                "mean_value_absolute_diff": value_diff["mean_absolute_difference"],
                "mean_cost_ratio": mean_cost_ratio,
                "n_eval_states": len(self.eval_states),
                "n_initial_states": len(initial_states),
            },
        }