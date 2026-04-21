"""
Hamilton-Jacobi-Bellman (HJB) 问题求解与对比实验

本实验包含：
1. 自定义双积分器连续控制系统环境
2. RL 策略训练（PPO/SAC）
3. HJB 数值解法（有限差分法）
4. 对比分析：Policy 差异、Cost-to-go 差异、轨迹对比
"""

import numpy as np
import torch as th
from typing import Dict, Any
import os

from stable_baselines3 import PPO, SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.env_checker import check_env

from hjb_project.double_integrator_env import DoubleIntegratorEnv
from hjb_project.hjb_solver import HJBSolver
from hjb_project.comparison import ComparisonAnalyzer


def create_env():
    """创建双积分器环境"""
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
    return env


def train_ppo(env, total_timesteps=500000, save_path=None):
    """
    使用 PPO 算法训练 RL 策略
    
    :param env: 环境
    :param total_timesteps: 总训练步数
    :param save_path: 模型保存路径
    :return: 训练好的 PPO 模型
    """
    print("=" * 60)
    print("开始使用 PPO 算法训练 RL 策略...")
    print("=" * 60)
    
    # 创建向量化环境
    vec_env = make_vec_env(lambda: env, n_envs=4)
    
    # 创建 PPO 模型
    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.999,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=1,
        policy_kwargs=dict(
            net_arch=[dict(pi=[128, 128], vf=[128, 128])],
            activation_fn=th.nn.ReLU,
        ),
    )
    
    # 训练模型
    model.learn(total_timesteps=total_timesteps, progress_bar=True)
    
    # 保存模型
    if save_path:
        model.save(save_path)
        print(f"模型已保存到: {save_path}")
    
    print("PPO 训练完成！")
    return model


def train_sac(env, total_timesteps=300000, save_path=None):
    """
    使用 SAC 算法训练 RL 策略
    
    :param env: 环境
    :param total_timesteps: 总训练步数
    :param save_path: 模型保存路径
    :return: 训练好的 SAC 模型
    """
    print("=" * 60)
    print("开始使用 SAC 算法训练 RL 策略...")
    print("=" * 60)
    
    # 创建 SAC 模型
    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        buffer_size=1000000,
        learning_starts=1000,
        batch_size=256,
        tau=0.005,
        gamma=0.999,
        train_freq=1,
        gradient_steps=1,
        ent_coef="auto",
        verbose=1,
        policy_kwargs=dict(
            net_arch=[256, 256],
            activation_fn=th.nn.ReLU,
        ),
    )
    
    # 训练模型
    model.learn(total_timesteps=total_timesteps, progress_bar=True)
    
    # 保存模型
    if save_path:
        model.save(save_path)
        print(f"模型已保存到: {save_path}")
    
    print("SAC 训练完成！")
    return model


def solve_hjb(env, n_position=50, n_velocity=50, n_control=30):
    """
    使用数值方法求解 HJB 方程
    
    :param env: 双积分器环境
    :param n_position: 位置维度离散化点数
    :param n_velocity: 速度维度离散化点数
    :param n_control: 控制输入离散化点数
    :return: HJB 求解器
    """
    print("=" * 60)
    print("开始求解 HJB 方程（价值迭代法）...")
    print("=" * 60)
    
    # 创建 HJB 求解器
    hjb_solver = HJBSolver(
        env=env,
        n_position=n_position,
        n_velocity=n_velocity,
        n_control=n_control,
        discount_factor=0.999,
        max_iterations=500,
        tolerance=1e-4,
        verbose=True,
    )
    
    # 求解 HJB 方程
    V, policy = hjb_solver.solve(method="value_iteration")
    
    print(f"HJB 求解完成！价值函数形状: {V.shape}")
    return hjb_solver


def run_comparison(env, hjb_solver, rl_model):
    """
    运行对比分析
    
    :param env: 环境
    :param hjb_solver: HJB 求解器
    :param rl_model: RL 模型
    :return: 对比报告
    """
    print("=" * 60)
    print("开始对比分析 RL 策略与 HJB 最优解...")
    print("=" * 60)
    
    # 创建对比分析器
    analyzer = ComparisonAnalyzer(
        env=env,
        hjb_solver=hjb_solver,
        rl_model=rl_model,
        n_eval_states=100,
    )
    
    # 生成综合报告
    report = analyzer.generate_comprehensive_report()
    
    return report, analyzer


def print_report(report: Dict[str, Any]):
    """
    打印对比报告
    
    :param report: 对比报告
    """
    print("\n" + "=" * 60)
    print("对比分析报告")
    print("=" * 60)
    
    summary = report["summary"]
    policy_comp = report["policy_comparison"]
    value_comp = report["value_comparison"]
    trajectory_comp = report["trajectory_comparison"]
    
    print("\n【策略差异（Policy Difference）】")
    print(f"  平均绝对差异: {policy_comp['mean_absolute_difference']:.6f}")
    print(f"  标准差: {policy_comp['std_absolute_difference']:.6f}")
    print(f"  最大差异: {policy_comp['max_absolute_difference']:.6f}")
    print(f"  最小差异: {policy_comp['min_absolute_difference']:.6f}")
    print(f"  平均相对误差: {policy_comp['mean_relative_error']:.6f}")
    
    print("\n【代价函数差异（Cost-to-go Difference）】")
    print(f"  平均绝对差异: {value_comp['mean_absolute_difference']:.6f}")
    print(f"  标准差: {value_comp['std_absolute_difference']:.6f}")
    print(f"  最大差异: {value_comp['max_absolute_difference']:.6f}")
    print(f"  最小差异: {value_comp['min_absolute_difference']:.6f}")
    print(f"  平均相对误差: {value_comp['mean_relative_error']:.6f}")
    
    print("\n【轨迹对比（Trajectory Comparison）】")
    for i, traj in enumerate(trajectory_comp):
        initial_state = traj["initial_state"]
        print(f"\n  初始状态 {i+1}: 位置={initial_state[0]:.2f}, 速度={initial_state[1]:.2f}")
        print(f"    HJB 总代价: {traj['hjb']['total_cost']:.6f}")
        print(f"    HJB 步数: {traj['hjb']['n_steps']}")
        print(f"    RL 总代价: {traj['rl']['total_cost']:.6f}")
        print(f"    RL 步数: {traj['rl']['n_steps']}")
        print(f"    代价比率 (RL/HJB): {traj['cost_ratio']:.4f}")
        print(f"    平均状态差异: {traj['difference']['mean_state_difference']:.6f}")
        print(f"    平均控制差异: {traj['difference']['mean_control_difference']:.6f}")
    
    print("\n" + "=" * 60)
    print("总结")
    print("=" * 60)
    print(f"  评估状态数量: {summary['n_eval_states']}")
    print(f"  初始状态数量: {summary['n_initial_states']}")
    print(f"  平均策略绝对差异: {summary['mean_policy_absolute_diff']:.6f}")
    print(f"  平均代价函数绝对差异: {summary['mean_value_absolute_diff']:.6f}")
    print(f"  平均代价比率 (RL/HJB): {summary['mean_cost_ratio']:.4f}")
    
    if summary['mean_cost_ratio'] < 1.1:
        print("\n  ✅ RL 策略性能接近 HJB 最优解！")
    elif summary['mean_cost_ratio'] < 1.5:
        print("\n  ⚠️ RL 策略性能尚可，但有改进空间。")
    else:
        print("\n  ❌ RL 策略性能与 HJB 最优解有较大差距，需要更多训练或调整超参数。")


def main():
    """主函数：运行完整实验"""
    print("=" * 60)
    print("Hamilton-Jacobi-Bellman (HJB) 问题求解与对比实验")
    print("=" * 60)
    
    # 1. 创建环境
    print("\n[步骤 1] 创建双积分器环境...")
    env = create_env()
    
    # 检查环境是否符合 Gym 接口
    print("检查环境接口...")
    check_env(env, warn=True)
    print("环境检查通过！")
    
    # 2. 求解 HJB 方程
    print("\n[步骤 2] 求解 HJB 方程...")
    hjb_solver = solve_hjb(
        env,
        n_position=40,
        n_velocity=40,
        n_control=20,
    )
    
    # 3. 训练 RL 策略
    print("\n[步骤 3] 训练 RL 策略...")
    
    # 选择算法：PPO 或 SAC
    # PPO 适合 on-policy，SAC 适合 off-policy（样本效率更高）
    use_ppo = True  # 设置为 False 使用 SAC
    
    if use_ppo:
        rl_model = train_ppo(
            env,
            total_timesteps=300000,
            save_path="./hjb_project/ppo_model",
        )
    else:
        rl_model = train_sac(
            env,
            total_timesteps=200000,
            save_path="./hjb_project/sac_model",
        )
    
    # 4. 运行对比分析
    print("\n[步骤 4] 运行对比分析...")
    report, analyzer = run_comparison(env, hjb_solver, rl_model)
    
    # 5. 打印报告
    print_report(report)
    
    print("\n" + "=" * 60)
    print("实验完成！")
    print("=" * 60)
    
    return env, hjb_solver, rl_model, report, analyzer


if __name__ == "__main__":
    main()