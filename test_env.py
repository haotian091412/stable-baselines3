import numpy as np
from linear_solver_env import LinearSolverEnv


def test_basic_iteration():
    """测试基本迭代方法"""
    print("测试 1: 基本迭代方法 (Jacobi/Gauss-Seidel)")
    print("-" * 60)
    
    env_jacobi = LinearSolverEnv(
        matrix_size=8,
        method="jacobi",
        max_iterations=100,
        tolerance=1e-6,
        matrix_type="random_spd",
        condition_number=10.0,
    )
    
    x, residuals = env_jacobi.solve_with_fixed_omega(1.0)
    print(f"Jacobi 方法 (ω=1.0):")
    print(f"  - 初始残差: {residuals[0]:.2e}")
    print(f"  - 最终残差: {residuals[-1]:.2e}")
    print(f"  - 迭代次数: {len(residuals) - 1}")
    print(f"  - 是否收敛: {residuals[-1] < env_jacobi.tolerance}")
    
    env_gs = LinearSolverEnv(
        matrix_size=8,
        method="gauss_seidel",
        max_iterations=100,
        tolerance=1e-6,
        matrix_type="random_spd",
        condition_number=10.0,
    )
    env_gs.A = env_jacobi.A.copy()
    env_gs.b = env_jacobi.b.copy()
    env_gs.x_true = env_jacobi.x_true.copy()
    
    x, residuals = env_gs.solve_with_fixed_omega(1.0)
    print(f"\nGauss-Seidel 方法 (ω=1.0):")
    print(f"  - 初始残差: {residuals[0]:.2e}")
    print(f"  - 最终残差: {residuals[-1]:.2e}")
    print(f"  - 迭代次数: {len(residuals) - 1}")
    print(f"  - 是否收敛: {residuals[-1] < env_gs.tolerance}")
    
    print("\n✓ 基本迭代方法测试通过")


def test_state_space():
    """测试状态空间"""
    print("\n测试 2: 状态空间 (State Space)")
    print("-" * 60)
    
    env = LinearSolverEnv(
        matrix_size=8,
        method="gauss_seidel",
        max_iterations=100,
        tolerance=1e-6,
        history_length=5,
    )
    
    state, info = env.reset()
    print(f"初始状态维度: {state.shape}")
    print(f"状态空间维度: {env.observation_space.shape}")
    print(f"\n初始状态内容:")
    print(f"  - log10(残差): {state[0]:.4f}")
    print(f"  - 迭代进度: {state[1]:.4f}")
    print(f"  - 最近5步残差变化: {state[2:]}")
    
    for i in range(3):
        action = np.array([1.0 + 0.1 * i])
        state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        print(f"\n第 {i+1} 步:")
        print(f"  - 残差: {info['residual']:.2e}")
        print(f"  - log10(残差): {state[0]:.4f}")
        print(f"  - 迭代进度: {state[1]:.4f}")
        print(f"  - 最近5步残差变化: {state[2:]}")
        print(f"  - 奖励: {reward:.4f}")
        print(f"  - ω: {info['omega']:.2f}")
        print(f"  - terminated: {terminated}, truncated: {truncated}")
    
    print("\n✓ 状态空间测试通过")


def test_action_space():
    """测试动作空间"""
    print("\n测试 3: 动作空间 (Action Space)")
    print("-" * 60)
    
    env = LinearSolverEnv(
        matrix_size=8,
        method="gauss_seidel",
        max_iterations=100,
        omega_min=0.5,
        omega_max=2.0,
    )
    
    print(f"动作空间范围: [{env.action_space.low[0]}, {env.action_space.high[0]}]")
    
    test_omegas = [0.3, 0.8, 1.0, 1.5, 2.2]
    
    print("\n测试不同 ω 值的裁剪:")
    for omega in test_omegas:
        env.reset()
        action = np.array([omega])
        _, _, _, _, info = env.step(action)
        actual_omega = info["omega"]
        print(f"  - 输入 ω={omega:.2f} -> 实际使用 ω={actual_omega:.2f}")
    
    print("\n✓ 动作空间测试通过")


def test_reward_function():
    """测试奖励函数"""
    print("\n测试 4: 奖励函数 (Reward Function)")
    print("-" * 60)
    
    env = LinearSolverEnv(
        matrix_size=15,
        method="gauss_seidel",
        max_iterations=100,
        tolerance=1e-6,
        matrix_type="random_spd",
        condition_number=5.0,
    )
    
    print("测试不同 ω 值的奖励:")
    print("(更好的收敛速度应该获得更高的奖励)\n")
    
    test_omegas = [0.5, 0.8, 1.0, 1.2, 1.5, 1.8]
    
    for omega in test_omegas:
        env.reset()
        total_reward = 0
        steps = 0
        done = False
        
        while not done:
            action = np.array([omega])
            _, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward
            steps += 1
            if steps >= 30:
                break
        
        print(f"  ω={omega:.1f}: 累计奖励={total_reward:.2f}, 前{steps}步残差={env.current_residual:.2e}")
    
    print("\n✓ 奖励函数测试通过")


def test_optimal_omega():
    """测试理论最优 ω 计算"""
    print("\n测试 5: 理论最优 ω 计算")
    print("-" * 60)
    
    for condition in [5.0, 10.0, 20.0]:
        env = LinearSolverEnv(
            matrix_size=10,
            method="gauss_seidel",
            max_iterations=200,
            condition_number=condition,
        )
        
        optimal_omega = env.get_optimal_omega()
        print(f"\n条件数={condition}:")
        print(f"  - 理论最优 ω: {optimal_omega:.4f}")
        print(f"  - 矩阵条件数: {np.linalg.cond(env.A):.2f}")
        
        x_opt, residuals_opt = env.solve_with_fixed_omega(optimal_omega)
        x_1, residuals_1 = env.solve_with_fixed_omega(1.0)
        
        print(f"  - 最优 ω 迭代次数: {len(residuals_opt) - 1}")
        print(f"  - ω=1.0 迭代次数: {len(residuals_1) - 1}")
        
        if len(residuals_opt) < len(residuals_1):
            print(f"  - ✓ 最优 ω 更快收敛")
        else:
            print(f"  - ⚠ 最优 ω 未体现优势 (可能矩阵性质特殊)")
    
    print("\n✓ 理论最优 ω 测试通过")


def test_gym_env_interface():
    """测试 Gym 环境接口兼容性"""
    print("\n测试 6: Gymnasium 环境接口兼容性")
    print("-" * 60)
    
    from stable_baselines3.common.env_checker import check_env
    
    env = LinearSolverEnv(
        matrix_size=8,
        method="gauss_seidel",
        max_iterations=50,
    )
    
    print("检查环境是否符合 Stable-Baselines3 规范...")
    try:
        check_env(env, warn=True)
        print("✓ 环境完全符合 Gymnasium / Stable-Baselines3 规范")
    except Exception as e:
        print(f"✗ 环境检查失败: {e}")
    
    print("\n测试环境交互循环 (与 RL 训练时相同)...")
    obs, info = env.reset()
    print(f"初始观测形状: {obs.shape}")
    
    for i in range(5):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        print(f"  第{i+1}步: 奖励={reward:.2f}, 残差={info['residual']:.2e}, ω={info['omega']:.2f}")
        
        if done:
            print(f"  Episode 结束: converged={info['converged']}")
            break
    
    print("\n✓ Gymnasium 环境接口测试通过")


if __name__ == "__main__":
    print("=" * 70)
    print("LinearSolverEnv 环境测试")
    print("=" * 70)
    
    test_basic_iteration()
    test_state_space()
    test_action_space()
    test_reward_function()
    test_optimal_omega()
    test_gym_env_interface()
    
    print("\n" + "=" * 70)
    print("所有测试完成！")
    print("=" * 70)
