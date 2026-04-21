"""
快速测试脚本：验证环境和 HJB 求解器的基本功能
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
    print("=" * 50)
    print("测试双积分器环境...")
    print("=" * 50)
    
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
    
    # 重置环境
    state, info = env.reset()
    print(f"初始状态: {state}")
    
    # 运行几个步骤
    total_reward = 0
    for i in range(10):
        action = env.action_space.sample()
        next_state, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        print(f"步骤 {i+1}: 动作={action[0]:.3f}, 状态={next_state}, 奖励={reward:.4f}")
        
        if terminated or truncated:
            print(f"Episode 结束! 终止: {terminated}, 截断: {truncated}")
            break
    
    print(f"总奖励: {total_reward:.4f}")
    
    # 测试解析解
    test_state = np.array([3.0, 0.0], dtype=np.float32)
    analytical_value = env.get_cost_to_go_analytical(test_state)
    analytical_control = env.get_optimal_control_analytical(test_state)
    print(f"\n状态 {test_state} 的解析解:")
    print(f"  代价函数: {analytical_value:.4f}")
    print(f"  最优控制: {analytical_control:.4f}")
    
    return env


def test_hjb_solver(env):
    """测试 HJB 求解器（使用较小的网格进行快速测试）"""
    print("\n" + "=" * 50)
    print("测试 HJB 求解器（快速模式）...")
    print("=" * 50)
    
    # 创建 HJB 求解器（使用较小的网格）
    hjb_solver = HJBSolver(
        env=env,
        n_position=20,
        n_velocity=20,
        n_control=10,
        discount_factor=0.999,
        max_iterations=100,
        tolerance=1e-3,
        verbose=True,
    )
    
    # 求解 HJB 方程
    print("\n开始价值迭代...")
    V, policy = hjb_solver.solve(method="value_iteration")
    
    print(f"\n价值函数形状: {V.shape}")
    print(f"策略函数形状: {policy.shape}")
    
    # 测试获取价值和控制
    test_states = [
        np.array([3.0, 0.0], dtype=np.float32),
        np.array([-2.0, 1.0], dtype=np.float32),
        np.array([0.0, 2.0], dtype=np.float32),
    ]
    
    print("\n测试状态查询:")
    for state in test_states:
        value = hjb_solver.get_value(state)
        control = hjb_solver.get_optimal_control(state)
        print(f"  状态 {state}:")
        print(f"    HJB 代价函数: {value:.4f}")
        print(f"    HJB 最优控制: {control:.4f}")
        
        # 与解析解比较
        analytical_value = env.get_cost_to_go_analytical(state)
        analytical_control = env.get_optimal_control_analytical(state)
        print(f"    解析解代价函数: {analytical_value:.4f}")
        print(f"    解析解最优控制: {analytical_control:.4f}")
        print(f"    控制差异: {abs(control - analytical_control):.4f}")
    
    # 测试轨迹模拟
    print("\n测试轨迹模拟:")
    initial_state = np.array([3.0, 0.0], dtype=np.float32)
    states, controls, costs = hjb_solver.simulate_trajectory(initial_state, max_steps=200)
    
    print(f"  初始状态: {initial_state}")
    print(f"  轨迹长度: {len(states)}")
    print(f"  最终状态: {states[-1]}")
    print(f"  总代价: {np.sum(costs):.4f}")
    print(f"  前 5 个状态: {states[:5]}")
    print(f"  前 5 个控制: {controls[:5]}")
    
    return hjb_solver


def main():
    """主测试函数"""
    print("=" * 50)
    print("HJB 项目快速测试")
    print("=" * 50)
    
    # 测试环境
    env = test_environment()
    
    # 测试 HJB 求解器
    hjb_solver = test_hjb_solver(env)
    
    print("\n" + "=" * 50)
    print("快速测试完成！")
    print("=" * 50)
    print("\n提示:")
    print("  - 运行 main.py 进行完整实验（包括 RL 训练和详细对比）")
    print("  - 快速测试使用了较小的网格，完整实验请使用 main.py")


if __name__ == "__main__":
    main()