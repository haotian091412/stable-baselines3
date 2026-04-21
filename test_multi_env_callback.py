import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from linear_solver_env import LinearSolverEnv
from train_rl_solver import RewardLoggerCallback


def test_single_env_callback():
    """测试单环境回调"""
    print("=" * 70)
    print("测试 1: 单环境回调 (n_envs=1)")
    print("=" * 70)
    
    env_config = {
        "matrix_size": 8,
        "method": "gauss_seidel",
        "max_iterations": 50,
        "tolerance": 1e-6,
        "condition_number": 10.0,
    }
    
    def make_env():
        env = LinearSolverEnv(**env_config)
        return Monitor(env)
    
    env = make_vec_env(make_env, n_envs=1)
    
    callback = RewardLoggerCallback(verbose=1)
    
    model = PPO(
        "MlpPolicy",
        env,
        n_steps=32,
        batch_size=16,
        n_epochs=2,
        verbose=0,
    )
    
    model.learn(total_timesteps=100, callback=callback)
    
    print(f"\n结果:")
    print(f"  - 记录的 episode 数: {len(callback.episode_rewards)}")
    print(f"  - 平均奖励: {np.mean(callback.episode_rewards):.2f}")
    print(f"  - 平均迭代次数: {np.mean(callback.episode_iterations):.1f}")
    
    if len(callback.episode_rewards) > 0:
        print(f"  - 最后一个 episode 的 ω 数量: {len(callback.episode_omegas[-1])}")
        print("  ✓ 单环境回调测试通过")
    else:
        print("  ⚠ 没有记录到 episode（可能步数太少）")
    
    return callback


def test_multi_env_callback():
    """测试多环境回调"""
    print("\n" + "=" * 70)
    print("测试 2: 多环境回调 (n_envs=4)")
    print("=" * 70)
    
    env_config = {
        "matrix_size": 8,
        "method": "gauss_seidel",
        "max_iterations": 50,
        "tolerance": 1e-6,
        "condition_number": 10.0,
    }
    
    def make_env():
        env = LinearSolverEnv(**env_config)
        return Monitor(env)
    
    n_envs = 4
    env = make_vec_env(make_env, n_envs=n_envs)
    
    callback = RewardLoggerCallback(verbose=1)
    
    model = PPO(
        "MlpPolicy",
        env,
        n_steps=32,
        batch_size=32,
        n_epochs=2,
        verbose=0,
    )
    
    model.learn(total_timesteps=200, callback=callback)
    
    print(f"\n结果:")
    print(f"  - 并行环境数: {n_envs}")
    print(f"  - 记录的 episode 总数: {len(callback.episode_rewards)}")
    
    if len(callback.episode_rewards) > 0:
        stats = callback.get_statistics()
        print(f"  - 平均奖励: {stats['mean_reward']:.2f} ± {stats['std_reward']:.2f}")
        print(f"  - 平均残差: {stats['mean_residual']:.2e}")
        print(f"  - 平均迭代次数: {stats['mean_iterations']:.1f}")
        print(f"  - 平均 ω: {stats['mean_omega']:.3f}")
        
        print("\n验证各环境独立跟踪:")
        print(f"  - 第 1 个 episode 迭代次数: {callback.episode_iterations[0]}")
        print(f"  - 第 2 个 episode 迭代次数: {callback.episode_iterations[1] if len(callback.episode_iterations) > 1 else 'N/A'}")
        print(f"  - 第 3 个 episode 迭代次数: {callback.episode_iterations[2] if len(callback.episode_iterations) > 2 else 'N/A'}")
        
        if len(callback.episode_rewards) >= n_envs:
            print("\n  ✓ 多环境回调测试通过 - 所有环境的数据都被独立记录")
        else:
            print(f"\n  ⚠ 记录的 episode 数 ({len(callback.episode_rewards)}) 少于环境数 ({n_envs})，可能需要更多步数")
    else:
        print("  ⚠ 没有记录到 episode（可能步数太少）")
    
    return callback


def test_callback_statistics():
    """测试回调统计功能"""
    print("\n" + "=" * 70)
    print("测试 3: 回调统计功能")
    print("=" * 70)
    
    callback = RewardLoggerCallback()
    
    callback.episode_rewards = [10.0, 20.0, 30.0, 40.0]
    callback.episode_residuals = [1e-6, 1e-5, 1e-7, 1e-6]
    callback.episode_iterations = [10, 20, 15, 25]
    callback.episode_omegas = [[1.0, 1.1], [1.2, 1.3, 1.4], [1.0], [1.5, 1.6]]
    
    stats = callback.get_statistics()
    
    print(f"手动构造测试数据:")
    print(f"  - 奖励: {callback.episode_rewards}")
    print(f"  - 残差: {callback.episode_residuals}")
    print(f"  - 迭代次数: {callback.episode_iterations}")
    
    print(f"\n统计结果:")
    print(f"  - n_episodes: {stats['n_episodes']}")
    print(f"  - mean_reward: {stats['mean_reward']:.2f} (预期: 25.00)")
    print(f"  - std_reward: {stats['std_reward']:.2f} (预期: ~11.18)")
    print(f"  - mean_iterations: {stats['mean_iterations']:.1f} (预期: 17.5)")
    print(f"  - mean_omega: {stats['mean_omega']:.3f} (预期: ~1.278)")
    
    expected_mean_reward = 25.0
    if abs(stats['mean_reward'] - expected_mean_reward) < 0.01:
        print("\n  ✓ 统计功能测试通过")
    else:
        print(f"\n  ⚠ 统计结果可能有问题")


def compare_old_vs_new_callback():
    """对比原回调（单环境假设）和新回调的差异"""
    print("\n" + "=" * 70)
    print("原回调 vs 新回调的关键差异")
    print("=" * 70)
    
    print("""
原回调问题 (只适用于单环境):
┌─────────────────────────────────────────────────────────────┐
│ self.locals["rewards"][0]     ← 只取第 0 个环境的奖励       │
│ self.locals["infos"][0]       ← 只取第 0 个环境的信息       │
│ self.locals["dones"][0]       ← 只检查第 0 个环境是否结束    │
│ current_episode_reward (单一值) ← 无法跟踪多个环境           │
└─────────────────────────────────────────────────────────────┘

多环境时数据结构:
┌─────────────────────────────────────────────────────────────┐
│ rewards: np.ndarray, shape=(n_envs,)                        │
│          [r_env0, r_env1, r_env2, r_env3]                   │
│ dones: np.ndarray, shape=(n_envs,)                          │
│          [done_env0, done_env1, done_env2, done_env3]       │
│ infos: List[Dict], length=n_envs                             │
│          [info_env0, info_env1, info_env2, info_env3]       │
└─────────────────────────────────────────────────────────────┘

新回调解决方案:
┌─────────────────────────────────────────────────────────────┐
│ 1. _init_callback() 中获取 n_envs                           │
│ 2. 用数组/列表跟踪每个环境:                                   │
│    - _current_rewards: np.ndarray, shape=(n_envs,)         │
│    - _current_omegas: List[List[float]], length=n_envs     │
│ 3. 遍历所有环境: for env_idx in range(n_envs):              │
│    - 累加对应环境的奖励                                       │
│    - 收集对应环境的 ω                                         │
│    - 检查对应环境的 done                                      │
│ 4. 任一环境结束时:                                            │
│    - 记录该环境的 episode 数据                                │
│    - 重置该环境的跟踪变量                                     │
└─────────────────────────────────────────────────────────────┘
""")


if __name__ == "__main__":
    print("=" * 70)
    print("多环境回调测试")
    print("=" * 70)
    
    compare_old_vs_new_callback()
    
    callback1 = test_single_env_callback()
    callback4 = test_multi_env_callback()
    test_callback_statistics()
    
    print("\n" + "=" * 70)
    print("所有测试完成！")
    print("=" * 70)
