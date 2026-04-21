import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback
from typing import List, Dict, Tuple, Optional, Any
from linear_solver_env import LinearSolverEnv


class RewardLoggerCallback(BaseCallback):
    """
    记录训练过程中的奖励和残差（支持多环境）。
    
    对于多环境训练，需要：
    1. 使用数组/列表来跟踪每个环境的当前状态
    2. 遍历所有环境，分别处理每个环境的奖励、info 和终止信号
    3. 注意：VecEnv 在 done=True 时会自动重置环境
    """
    
    def __init__(self, verbose: int = 0):
        super(RewardLoggerCallback, self).__init__(verbose)
        
        self.episode_rewards: List[float] = []
        self.episode_residuals: List[float] = []
        self.episode_iterations: List[int] = []
        self.episode_omegas: List[List[float]] = []
        
        self._current_rewards: np.ndarray = np.array([])
        self._current_omegas: List[List[float]] = []
        self._n_envs: int = 0
    
    def _init_callback(self) -> None:
        """
        在训练开始时初始化，获取环境数量并准备跟踪数组。
        此方法在 init_callback() 中被调用，此时 self.model 已可用。
        """
        self._n_envs = self.training_env.num_envs
        
        self._current_rewards = np.zeros(self._n_envs, dtype=np.float32)
        self._current_omegas = [[] for _ in range(self._n_envs)]
        
        if self.verbose >= 1:
            print(f"RewardLoggerCallback 初始化: {self._n_envs} 个并行环境")
    
    def _on_step(self) -> bool:
        """
        每步调用，处理所有环境的奖励和终止信号。
        
        关键变量说明（来自 self.locals）：
        - rewards: np.ndarray, shape=(n_envs,), 每个环境的即时奖励
        - dones: np.ndarray, shape=(n_envs,), 每个环境是否终止
        - infos: List[Dict], length=n_envs, 每个环境的信息字典
        
        注意：
        - VecEnv 中，当 done=True 时，环境已自动重置
        - 终止前的最终观测存储在 info["terminal_observation"] 中
        """
        rewards = self.locals["rewards"]
        dones = self.locals["dones"]
        infos = self.locals["infos"]
        
        for env_idx in range(self._n_envs):
            self._current_rewards[env_idx] += rewards[env_idx]
            
            omega = infos[env_idx].get("omega", 1.0)
            self._current_omegas[env_idx].append(omega)
            
            if dones[env_idx]:
                episode_reward = self._current_rewards[env_idx]
                episode_omega = self._current_omegas[env_idx].copy()
                
                residual = infos[env_idx].get("residual", float("inf"))
                iteration = infos[env_idx].get("iteration", 0)
                
                if "terminal_observation" in infos[env_idx]:
                    pass
                
                self.episode_rewards.append(float(episode_reward))
                self.episode_residuals.append(float(residual))
                self.episode_iterations.append(int(iteration))
                self.episode_omegas.append(episode_omega)
                
                self._current_rewards[env_idx] = 0.0
                self._current_omegas[env_idx] = []
        
        return True
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取训练统计信息。
        
        Returns:
            包含统计信息的字典
        """
        if len(self.episode_rewards) == 0:
            return {
                "n_episodes": 0,
                "mean_reward": 0.0,
                "std_reward": 0.0,
                "mean_residual": float("inf"),
                "mean_iterations": 0,
            }
        
        all_omegas = []
        for omegas in self.episode_omegas:
            all_omegas.extend(omegas)
        
        return {
            "n_episodes": len(self.episode_rewards),
            "mean_reward": float(np.mean(self.episode_rewards)),
            "std_reward": float(np.std(self.episode_rewards)),
            "mean_residual": float(np.mean(self.episode_residuals)),
            "std_residual": float(np.std(self.episode_residuals)),
            "mean_iterations": float(np.mean(self.episode_iterations)),
            "std_iterations": float(np.std(self.episode_iterations)),
            "mean_omega": float(np.mean(all_omegas)) if all_omegas else 1.0,
            "std_omega": float(np.std(all_omegas)) if all_omegas else 0.0,
        }


class MultiEnvRewardLoggerCallback(BaseCallback):
    """
    另一种实现方式：使用 episode 级别的回调，更简单直观。
    通过 Monitor 包装器记录的 episode 信息来获取统计。
    """
    
    def __init__(self, verbose: int = 0):
        super(MultiEnvRewardLoggerCallback, self).__init__(verbose)
        
        self.episode_rewards: List[float] = []
        self.episode_lengths: List[int] = []
        self.episode_residuals: List[float] = []
        self.episode_omegas: List[List[float]] = []
        
        self._current_omegas: List[List[float]] = []
        self._n_envs: int = 0
    
    def _init_callback(self) -> None:
        self._n_envs = self.training_env.num_envs
        self._current_omegas = [[] for _ in range(self._n_envs)]
        
        if self.verbose >= 1:
            print(f"MultiEnvRewardLoggerCallback 初始化: {self._n_envs} 个并行环境")
    
    def _on_step(self) -> bool:
        """
        每步调用，收集 omega 值并检测 episode 结束。
        
        注意：使用 VecEnv 时，info 中的 "episode" 字段只有在
        环境被 Monitor 包装时才会存在。
        """
        infos = self.locals["infos"]
        dones = self.locals["dones"]
        
        for env_idx in range(self._n_envs):
            omega = infos[env_idx].get("omega", 1.0)
            self._current_omegas[env_idx].append(omega)
            
            if dones[env_idx]:
                if "episode" in infos[env_idx]:
                    episode_info = infos[env_idx]["episode"]
                    self.episode_rewards.append(float(episode_info["r"]))
                    self.episode_lengths.append(int(episode_info["l"]))
                
                residual = infos[env_idx].get("residual", float("inf"))
                self.episode_residuals.append(float(residual))
                self.episode_omegas.append(self._current_omegas[env_idx].copy())
                
                self._current_omegas[env_idx] = []
        
        return True


def train_ppo_agent(
    env_config: Dict,
    total_timesteps: int = 100000,
    learning_rate: float = 3e-4,
    batch_size: int = 64,
    n_epochs: int = 10,
    n_steps: int = 2048,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_range: float = 0.2,
    n_envs: int = 1,
    verbose: int = 1,
) -> Tuple[PPO, RewardLoggerCallback]:
    """
    训练 PPO 智能体来学习最优的动态 ω（支持多环境并行训练）。
    
    多环境训练的优势：
    1. 更快的数据收集：n_envs 个环境同时交互
    2. 更多样化的经验：不同环境可能遇到不同状态
    3. 更稳定的训练：批量数据来自多个环境
    
    注意：
    - n_steps 是每个环境每轮收集的步数
    - 实际每轮收集的总样本数 = n_envs * n_steps
    - batch_size 应该能被 n_envs 整除（或不小于 n_envs）
    
    Args:
        env_config: 环境配置字典
        total_timesteps: 总训练步数（所有环境的总步数）
        learning_rate: 学习率
        batch_size: 批次大小（每次更新的样本数）
        n_epochs: 每个批次的训练轮数
        n_steps: 每个环境每次收集的步数
        gamma: 折扣因子
        gae_lambda: GAE lambda 参数
        clip_range: PPO 裁剪范围
        n_envs: 并行环境数量
        verbose: 详细程度
        
    Returns:
        训练好的 PPO 模型和奖励回调
    """
    from stable_baselines3.common.monitor import Monitor
    
    def make_env():
        env = LinearSolverEnv(**env_config)
        env = Monitor(env)
        return env
    
    env = make_vec_env(make_env, n_envs=n_envs)
    
    if verbose >= 1:
        print(f"训练配置:")
        print(f"  - 并行环境数: {n_envs}")
        print(f"  - 每环境每轮步数: {n_steps}")
        print(f"  - 每轮总样本数: {n_envs * n_steps}")
        print(f"  - 批次大小: {batch_size}")
        print(f"  - 每轮训练轮数: {n_epochs}")
        print(f"  - 总训练步数: {total_timesteps}")
    
    callback = RewardLoggerCallback(verbose=verbose)
    
    actual_batch_size = max(batch_size, n_envs)
    actual_batch_size = min(actual_batch_size, n_envs * n_steps)
    
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=learning_rate,
        batch_size=actual_batch_size,
        n_epochs=n_epochs,
        n_steps=n_steps,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        verbose=verbose,
        policy_kwargs={
            "net_arch": [64, 64],
        },
    )
    
    model.learn(
        total_timesteps=total_timesteps,
        callback=callback,
    )
    
    if verbose >= 1 and len(callback.episode_rewards) > 0:
        stats = callback.get_statistics()
        print(f"\n训练统计:")
        print(f"  - 总 episode 数: {stats['n_episodes']}")
        print(f"  - 平均奖励: {stats['mean_reward']:.2f} ± {stats['std_reward']:.2f}")
        print(f"  - 平均残差: {stats['mean_residual']:.2e}")
        print(f"  - 平均迭代次数: {stats['mean_iterations']:.1f}")
        print(f"  - 平均 ω: {stats['mean_omega']:.3f} ± {stats['std_omega']:.3f}")
    
    return model, callback


def evaluate_rl_agent(
    model: PPO,
    env_config: Dict,
    num_episodes: int = 10,
    deterministic: bool = True,
) -> Dict:
    """
    评估 RL 智能体的性能。
    
    Args:
        model: 训练好的 PPO 模型
        env_config: 环境配置
        num_episodes: 评估的 episode 数量
        deterministic: 是否使用确定性策略
        
    Returns:
        包含评估结果的字典
    """
    env = LinearSolverEnv(**env_config)
    
    all_residuals: List[List[float]] = []
    all_omegas: List[List[float]] = []
    all_iterations: List[int] = []
    all_converged: List[bool] = []
    
    for _ in range(num_episodes):
        obs, _ = env.reset()
        done = False
        episode_residuals = [env.current_residual]
        episode_omegas = []
        
        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            episode_residuals.append(env.current_residual)
            episode_omegas.append(info["omega"])
        
        all_residuals.append(episode_residuals)
        all_omegas.append(episode_omegas)
        all_iterations.append(info["iteration"])
        all_converged.append(info["converged"])
    
    return {
        "residuals": all_residuals,
        "omegas": all_omegas,
        "iterations": all_iterations,
        "converged": all_converged,
        "avg_iterations": np.mean(all_iterations),
        "convergence_rate": np.mean(all_converged),
    }


def run_comparison_experiments(
    env_config: Dict,
    rl_model: Optional[PPO] = None,
    fixed_omegas: List[float] = [0.8, 1.0, 1.2, 1.5],
    num_runs: int = 5,
) -> Dict[str, Dict]:
    """
    运行对比实验：
    1. 固定 ω 值
    2. 理论最优 ω
    3. RL 动态 ω
    
    Args:
        env_config: 环境配置
        rl_model: 训练好的 RL 模型（可选）
        fixed_omegas: 要对比的固定 ω 值列表
        num_runs: 每种方法的运行次数
        
    Returns:
        包含所有对比结果的字典
    """
    results = {}
    
    for omega in fixed_omegas:
        results[f"fixed_omega_{omega}"] = {
            "residuals": [],
            "iterations": [],
            "converged": [],
        }
    
    results["optimal_omega"] = {
        "residuals": [],
        "iterations": [],
        "converged": [],
        "omega_values": [],
    }
    
    if rl_model is not None:
        results["rl_dynamic_omega"] = {
            "residuals": [],
            "iterations": [],
            "converged": [],
            "omega_values": [],
        }
    
    for run_idx in range(num_runs):
        env = LinearSolverEnv(**env_config)
        
        A = env.A.copy()
        b = env.b.copy()
        x_true = env.x_true.copy()
        
        for omega in fixed_omegas:
            env_test = LinearSolverEnv(**env_config)
            env_test.A = A.copy()
            env_test.b = b.copy()
            env_test.x_true = x_true.copy()
            
            x, residuals = env_test.solve_with_fixed_omega(omega)
            final_residual = residuals[-1]
            converged = final_residual < env_test.tolerance
            
            results[f"fixed_omega_{omega}"]["residuals"].append(residuals)
            results[f"fixed_omega_{omega}"]["iterations"].append(len(residuals) - 1)
            results[f"fixed_omega_{omega}"]["converged"].append(converged)
        
        env_opt = LinearSolverEnv(**env_config)
        env_opt.A = A.copy()
        env_opt.b = b.copy()
        env_opt.x_true = x_true.copy()
        
        optimal_omega = env_opt.get_optimal_omega()
        x, residuals = env_opt.solve_with_fixed_omega(optimal_omega)
        final_residual = residuals[-1]
        converged = final_residual < env_opt.tolerance
        
        results["optimal_omega"]["residuals"].append(residuals)
        results["optimal_omega"]["iterations"].append(len(residuals) - 1)
        results["optimal_omega"]["converged"].append(converged)
        results["optimal_omega"]["omega_values"].append(optimal_omega)
        
        if rl_model is not None:
            env_rl = LinearSolverEnv(**env_config)
            env_rl.A = A.copy()
            env_rl.b = b.copy()
            env_rl.x_true = x_true.copy()
            
            obs, _ = env_rl.reset()
            residuals_rl = [env_rl.current_residual]
            omegas_rl = []
            done = False
            
            while not done:
                action, _ = rl_model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env_rl.step(action)
                done = terminated or truncated
                residuals_rl.append(env_rl.current_residual)
                omegas_rl.append(info["omega"])
            
            converged = info["converged"]
            results["rl_dynamic_omega"]["residuals"].append(residuals_rl)
            results["rl_dynamic_omega"]["iterations"].append(info["iteration"])
            results["rl_dynamic_omega"]["converged"].append(converged)
            results["rl_dynamic_omega"]["omega_values"].append(omegas_rl)
    
    for method in results:
        results[method]["avg_iterations"] = np.mean(results[method]["iterations"])
        results[method]["convergence_rate"] = np.mean(results[method]["converged"])
    
    return results


def plot_comparison_results(results: Dict[str, Dict], save_path: Optional[str] = None):
    """
    绘制对比结果图表。
    
    Args:
        results: 对比实验结果
        save_path: 保存图表的路径（可选）
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    ax1 = axes[0, 0]
    methods = list(results.keys())
    colors = plt.cm.tab10(np.linspace(0, 1, len(methods)))
    
    for idx, method in enumerate(methods):
        residuals_list = results[method]["residuals"]
        
        if len(residuals_list) == 0:
            continue
        
        max_len = max(len(r) for r in residuals_list)
        padded_residuals = []
        for r in residuals_list:
            padded = np.zeros(max_len)
            padded[:len(r)] = r
            padded[len(r):] = r[-1]
            padded_residuals.append(padded)
        
        residuals_array = np.array(padded_residuals)
        mean_residuals = np.mean(residuals_array, axis=0)
        std_residuals = np.std(residuals_array, axis=0)
        
        iterations = np.arange(max_len)
        ax1.semilogy(iterations, mean_residuals, label=method, color=colors[idx], linewidth=2)
        ax1.fill_between(
            iterations,
            np.maximum(mean_residuals - std_residuals, 1e-15),
            mean_residuals + std_residuals,
            alpha=0.3,
            color=colors[idx]
        )
    
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("Residual ||Ax - b||")
    ax1.set_title("Convergence Curves: Iteration vs Residual")
    ax1.legend()
    ax1.grid(True, which="both", alpha=0.3)
    
    ax2 = axes[0, 1]
    avg_iterations = [results[m]["avg_iterations"] for m in methods]
    bars = ax2.bar(methods, avg_iterations, color=colors, alpha=0.7)
    
    for bar, method in zip(bars, methods):
        conv_rate = results[method]["convergence_rate"] * 100
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{conv_rate:.1f}%",
            ha="center",
            fontsize=10
        )
    
    ax2.set_xlabel("Method")
    ax2.set_ylabel("Average Iterations")
    ax2.set_title("Average Iterations by Method\n(Convergence Rate shown above bars)")
    ax2.tick_params(axis="x", rotation=45)
    ax2.grid(True, alpha=0.3, axis="y")
    
    ax3 = axes[1, 0]
    if "rl_dynamic_omega" in results and len(results["rl_dynamic_omega"]["omega_values"]) > 0:
        all_omegas = []
        for omegas in results["rl_dynamic_omega"]["omega_values"]:
            all_omegas.extend(omegas)
        
        ax3.hist(all_omegas, bins=30, edgecolor="black", alpha=0.7, color=colors[methods.index("rl_dynamic_omega")])
        ax3.set_xlabel("Omega Value")
        ax3.set_ylabel("Frequency")
        ax3.set_title("Distribution of Dynamic Omega Values (RL)")
        ax3.axvline(x=1.0, color="r", linestyle="--", label="Omega=1.0 (GS/Jacobi)")
        ax3.legend()
        ax3.grid(True, alpha=0.3)
    
    ax4 = axes[1, 1]
    if "optimal_omega" in results:
        optimal_omegas = results["optimal_omega"]["omega_values"]
        ax4.hist(optimal_omegas, bins=20, edgecolor="black", alpha=0.7, color="g")
        ax4.set_xlabel("Optimal Omega Value")
        ax4.set_ylabel("Frequency")
        ax4.set_title("Distribution of Theoretical Optimal Omega")
        ax4.axvline(x=1.0, color="r", linestyle="--", label="Omega=1.0")
        ax4.legend()
        ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"图表已保存至: {save_path}")
    
    plt.show()


def print_comparison_summary(results: Dict[str, Dict]):
    """打印对比实验的总结"""
    print("\n" + "=" * 80)
    print("对比实验总结")
    print("=" * 80)
    
    methods = list(results.keys())
    
    print(f"\n{'方法':<25} {'平均迭代次数':<15} {'收敛率':<15}")
    print("-" * 60)
    
    for method in methods:
        avg_iter = results[method]["avg_iterations"]
        conv_rate = results[method]["convergence_rate"] * 100
        print(f"{method:<25} {avg_iter:<15.1f} {conv_rate:<15.1f}%")
    
    print("\n" + "=" * 80)
    print("详细信息")
    print("=" * 80)
    
    for method in methods:
        print(f"\n方法: {method}")
        print(f"  - 平均迭代次数: {results[method]['avg_iterations']:.1f}")
        print(f"  - 收敛率: {results[method]['convergence_rate']*100:.1f}%")
        
        if "omega_values" in results[method] and len(results[method]["omega_values"]) > 0:
            if method == "optimal_omega":
                omegas = results[method]["omega_values"]
                print(f"  - Omega 均值: {np.mean(omegas):.3f}")
                print(f"  - Omega 标准差: {np.std(omegas):.3f}")
            elif method == "rl_dynamic_omega":
                all_omegas = []
                for om in results[method]["omega_values"]:
                    all_omegas.extend(om)
                if all_omegas:
                    print(f"  - Omega 均值: {np.mean(all_omegas):.3f}")
                    print(f"  - Omega 标准差: {np.std(all_omegas):.3f}")
                    print(f"  - Omega 范围: [{min(all_omegas):.3f}, {max(all_omegas):.3f}]")


if __name__ == "__main__":
    print("=" * 80)
    print("RL 加速线性方程组迭代求解 - 训练与对比实验")
    print("=" * 80)
    
    n_envs = 4
    
    env_config = {
        "matrix_size": 15,
        "method": "gauss_seidel",
        "max_iterations": 500,
        "tolerance": 1e-6,
        "history_length": 5,
        "omega_min": 0.5,
        "omega_max": 2.0,
        "matrix_type": "random_spd",
        "condition_number": 20.0,
    }
    
    print(f"\n环境配置:")
    print(f"  - 矩阵大小: {env_config['matrix_size']} x {env_config['matrix_size']}")
    print(f"  - 迭代方法: {env_config['method']}")
    print(f"  - 矩阵类型: {env_config['matrix_type']}")
    print(f"  - 条件数: {env_config['condition_number']}")
    print(f"  - 并行环境数: {n_envs}")
    
    print("\n" + "-" * 80)
    print("步骤 1: 训练 PPO 智能体（多环境并行）")
    print("-" * 80)
    
    model, callback = train_ppo_agent(
        env_config=env_config,
        total_timesteps=150000,
        learning_rate=3e-4,
        batch_size=128,
        n_epochs=10,
        n_steps=512,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        n_envs=n_envs,
        verbose=1,
    )
    
    model_save_path = "/Users/haotianma/Documents/gsb_project/solo/2/stable-baselines3/rl_linear_solver_model"
    model.save(model_save_path)
    print(f"\n模型已保存至: {model_save_path}")
    
    print("\n" + "-" * 80)
    print("步骤 2: 评估 RL 智能体")
    print("-" * 80)
    
    eval_results = evaluate_rl_agent(
        model=model,
        env_config=env_config,
        num_episodes=10,
        deterministic=True,
    )
    
    print(f"\nRL 智能体评估结果:")
    print(f"  - 平均迭代次数: {eval_results['avg_iterations']:.1f}")
    print(f"  - 收敛率: {eval_results['convergence_rate']*100:.1f}%")
    
    print("\n" + "-" * 80)
    print("步骤 3: 运行对比实验")
    print("-" * 80)
    
    comparison_results = run_comparison_experiments(
        env_config=env_config,
        rl_model=model,
        fixed_omegas=[0.8, 1.0, 1.2, 1.5],
        num_runs=10,
    )
    
    print_comparison_summary(comparison_results)
    
    print("\n" + "-" * 80)
    print("步骤 4: 生成对比图表")
    print("-" * 80)
    
    plot_save_path = "/Users/haotianma/Documents/gsb_project/solo/2/stable-baselines3/comparison_results.png"
    plot_comparison_results(comparison_results, save_path=plot_save_path)
    
    print("\n" + "=" * 80)
    print("实验完成！")
    print("=" * 80)
