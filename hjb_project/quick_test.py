"""
快速测试脚本：验证 HJB 求解器（时间离散化近似）
"""

import numpy as np
import sys
import os

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hjb_project.double_integrator_env import DoubleIntegratorEnv
from hjb_project.hjb_solver import HJBSolver


def test_environment():
    """测试双积分器环境"""
    print("=" * 60)
    print("测试双积分器环境...")
    print("=" * 60)
    
    # 创建环境
    env = DoubleIntegratorEnv(
        Q=1.0,
        R=0.1,
        max_control=2.0,
        max_position=5.0,
        max_velocity=5.0,
        dt=0.01,
        max_episode_steps=500,
        goal_tolerance=0.1,
    )
    
    print(f"观察空间: {env.observation_space}")
    print(f"动作空间: {env.action_space}")
    print(f"代价权重: Q={env.Q}, R={env.R}")
    print(f"时间步长: dt={env.dt}")
    
    # 重置环境
    state, info = env.reset()
    print(f"\n初始状态: {state}")
    
    # 运行几个步骤
    total_reward = 0
    for i in range(5):
        action = env.action_space.sample()
        next_state, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        print(f"步骤 {i+1}: 动作={action[0]:.3f}, 状态={next_state}, 奖励={reward:.4f}")
        
        if terminated or truncated:
            print(f"Episode 结束! 终止: {terminated}, 截断: {truncated}")
            break
    
    print(f"总奖励: {total_reward:.4f}")
    
    # 测试解析解
    test_states = [
        np.array([3.0, 0.0], dtype=np.float32),
        np.array([-2.0, 1.0], dtype=np.float32),
        np.array([0.0, 2.0], dtype=np.float32),
    ]
    
    print("\n【解析解测试（LQR 近似）】")
    for state in test_states:
        analytical_value = env.get_cost_to_go_analytical(state)
        analytical_control = env.get_optimal_control_analytical(state)
        print(f"状态 {state}:")
        print(f"  解析代价函数: {analytical_value:.4f}")
        print(f"  解析最优控制: {analytical_control:.4f}")
    
    return env


def test_hjb_solver(env):
    """测试 HJB 求解器（时间离散化近似）"""
    print("\n" + "=" * 60)
    print("测试 HJB 求解器（时间离散化近似）")
    print("=" * 60)
    
    print("\n【理论背景】")
    print("连续时间 HJB 方程:")
    print("  0 = min_u [L(x, u) + ∇V(x) · f(x, u)]")
    print("\n对于双积分器系统:")
    print("  L(x, u) = Q·p² + R·u²  (运行代价)")
    print("  f(x, u) = [v, u]        (系统动态)")
    print("\n时间离散化近似（使用欧拉积分）:")
    print("  V(x) ≈ min_u [L(x, u)·dt + V(f(x, u)·dt)]")
    print(f"  其中 f(x, u)·dt = [p + v·dt, v + u·dt]")
    print(f"\n当 dt → 0 且迭代次数 → ∞ 时，这个近似收敛到连续时间 HJB 的解。")
    print("\n本实现使用时间离散化方法，因为它:")
    print("  1. 数值稳定")
    print("  2. 易于实现")
    print("  3. 对于小的 dt 是连续时间的良好近似")
    
    # 创建 HJB 求解器（使用较小的网格进行快速测试）
    print("\n【HJB 求解器初始化】")
    hjb_solver = HJBSolver(
        env=env,
        n_position=30,
        n_velocity=30,
        n_control=20,
        max_iterations=200,
        tolerance=1e-4,
        verbose=True,
    )
    
    # 求解 HJB 方程（使用价值迭代）
    print("\n【求解 HJB 方程（价值迭代）】")
    V, policy = hjb_solver.solve(method="value_iteration")
    
    print(f"\n价值函数形状: {V.shape}")
    print(f"策略函数形状: {policy.shape}")
    print(f"价值函数范围: [{V.min():.4f}, {V.max():.4f}]")
    print(f"策略函数范围: [{policy.min():.4f}, {policy.max():.4f}]")
    
    # 测试状态查询
    print("\n【状态查询测试】")
    test_states = [
        np.array([3.0, 0.0], dtype=np.float32),
        np.array([-2.0, 1.0], dtype=np.float32),
        np.array([0.0, 2.0], dtype=np.float32),
        np.array([1.0, -1.0], dtype=np.float32),
    ]
    
    for state in test_states:
        # HJB 数值解
        hjb_value = hjb_solver.get_value(state)
        hjb_control = hjb_solver.get_optimal_control(state)
        
        # 解析解
        analytical_value = env.get_cost_to_go_analytical(state)
        analytical_control = env.get_optimal_control_analytical(state)
        
        print(f"\n状态 {state}:")
        print(f"  HJB 数值解:")
        print(f"    代价函数 V(x): {hjb_value:.4f}")
        print(f"    最优控制 u*:  {hjb_control:.4f}")
        print(f"  解析解 (LQR 近似):")
        print(f"    代价函数 V(x): {analytical_value:.4f}")
        print(f"    最优控制 u*:  {analytical_control:.4f}")
        print(f"  差异:")
        print(f"    代价函数差异: {abs(hjb_value - analytical_value):.4f}")
        print(f"    控制差异:     {abs(hjb_control - analytical_control):.4f}")
    
    # 测试轨迹模拟
    print("\n【轨迹模拟测试】")
    initial_states = [
        np.array([3.0, 0.0], dtype=np.float32),
        np.array([-2.0, 1.0], dtype=np.float32),
    ]
    
    for initial_state in initial_states:
        print(f"\n初始状态: {initial_state}")
        
        # 使用 HJB 最优策略模拟轨迹
        states, controls, costs = hjb_solver.simulate_trajectory(initial_state, max_steps=300)
        
        print(f"  轨迹长度: {len(states)} 步")
        print(f"  初始状态: {states[0]}")
        print(f"  最终状态: {states[-1]}")
        print(f"  总代价: {np.sum(costs):.4f}")
        print(f"  前 3 个状态: {states[:3]}")
        print(f"  前 5 个控制: {controls[:5]}")
        print(f"  后 5 个控制: {controls[-5:] if len(controls) >= 5 else controls}")
        
        # 检查是否到达目标
        final_state = states[-1]
        goal_reached = (abs(final_state[0]) < env.goal_tolerance and 
                        abs(final_state[1]) < env.goal_tolerance)
        print(f"  是否到达目标: {'✓ 是' if goal_reached else '✗ 否'}")
    
    # 测试策略迭代方法
    print("\n" + "=" * 60)
    print("测试策略迭代方法...")
    print("=" * 60)
    
    # 创建新的求解器用于策略迭代测试
    hjb_solver_pi = HJBSolver(
        env=env,
        n_position=20,
        n_velocity=20,
        n_control=15,
        max_iterations=50,
        tolerance=1e-4,
        verbose=True,
    )
    
    # 使用策略迭代求解
    V_pi, policy_pi = hjb_solver_pi.solve(method="policy_iteration")
    
    print(f"\n策略迭代结果:")
    print(f"  价值函数范围: [{V_pi.min():.4f}, {V_pi.max():.4f}]")
    print(f"  策略函数范围: [{policy_pi.min():.4f}, {policy_pi.max():.4f}]")
    
    return hjb_solver


def main():
    """主测试函数"""
    print("=" * 60)
    print("HJB 求解器验证测试")
    print("=" * 60)
    print("\n本测试验证:")
    print("  1. 双积分器环境的正确性")
    print("  2. HJB 方程的数值求解（时间离散化近似）")
    print("  3. 价值迭代和策略迭代算法")
    print("  4. 轨迹模拟功能")
    print("\n重要说明:")
    print("  本实现使用时间离散化方法来近似连续时间 HJB 方程。")
    print("  直接求解连续时间 PDE（非线性偏微分方程）在数值上更具挑战性，")
    print("  需要迎风差分、伪时间步进等技术来确保稳定性。")
    print("  时间离散化方法更稳定、更易于实现，且对于小的 dt 是良好近似。")
    
    # 测试环境
    env = test_environment()
    
    # 测试 HJB 求解器
    hjb_solver = test_hjb_solver(env)
    
    print("\n" + "=" * 60)
    print("测试完成！")
    print("=" * 60)
    print("\n提示:")
    print("  - 本测试使用较小的网格进行快速验证")
    print("  - 运行 main.py 进行完整实验（包括 RL 训练和详细对比）")
    print("  - 完整实验使用更大的网格，结果更准确但耗时更长")
    print("\n关于连续时间 HJB 与离散时间 MDP 的区别:")
    print("  离散时间 MDP (Bellman 方程):")
    print("    V_{k+1}(x) = min_u [L(x, u)·dt + γ·V_k(f(x, u)·dt)]")
    print("    (使用状态转移和折扣因子)")
    print("  连续时间 HJB:")
    print("    0 = min_u [L(x, u) + ∇V(x)·f(x, u)]")
    print("    (求解 PDE，无折扣因子概念)")
    print("\n时间离散化近似:")
    print("  当 dt → 0 时，时间离散化方法收敛到连续时间 HJB 的解。")
    print("  本实现的 dt = 0.01，对于大多数应用是足够的。")


if __name__ == "__main__":
    main()