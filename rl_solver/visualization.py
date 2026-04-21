from typing import Dict, Any, List, Optional

import numpy as np
import matplotlib.pyplot as plt


def plot_comparison(
    results: Dict[str, Dict[str, Any]],
    system_name: str = "Unknown System",
    save_path: Optional[str] = None,
    show: bool = True,
) -> None:
    """
    绘制对比图：
    1. Δt 随时间变化曲线
    2. Error vs Computation Cost (步数作为代价)
    3. 状态轨迹对比
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Comparison of ODE Solvers - {system_name}", fontsize=14, fontweight='bold')

    colors = ['blue', 'orange', 'green', 'red', 'purple']
    markers = ['o', 's', '^', 'D', 'v']

    ax1 = axes[0, 0]
    for idx, (method_name, result) in enumerate(results.items()):
        history = result['history']
        t_values = history['t'][1:]
        dt_values = history['dt']
        
        if len(dt_values) > 0:
            ax1.step(t_values, dt_values, where='post', label=method_name, 
                     color=colors[idx % len(colors)], linewidth=1.5, alpha=0.8)
            ax1.scatter(t_values, dt_values, color=colors[idx % len(colors)], 
                       marker=markers[idx % len(markers)], s=15, alpha=0.6)

    ax1.set_xlabel('Time t', fontsize=11)
    ax1.set_ylabel('Time Step Δt', fontsize=11)
    ax1.set_title('Δt vs Time', fontsize=12)
    ax1.legend(loc='best', fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')

    ax2 = axes[0, 1]
    method_names = list(results.keys())
    total_errors = [result['total_error'] for result in results.values()]
    total_steps = [result['total_steps'] for result in results.values()]
    
    x_pos = np.arange(len(method_names))
    width = 0.35

    bars1 = ax2.bar(x_pos - width/2, total_errors, width, label='Total Error', color='skyblue', alpha=0.7)
    ax2.set_xlabel('Methods', fontsize=11)
    ax2.set_ylabel('Total Error', fontsize=11, color='steelblue')
    ax2.tick_params(axis='y', labelcolor='steelblue')

    ax2_twin = ax2.twinx()
    bars2 = ax2_twin.bar(x_pos + width/2, total_steps, width, label='Total Steps', color='coral', alpha=0.7)
    ax2_twin.set_ylabel('Total Steps', fontsize=11, color='coral')
    ax2_twin.tick_params(axis='y', labelcolor='coral')

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(method_names, rotation=15, ha='right')
    ax2.set_title('Error vs Computation Cost', fontsize=12)
    
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc='best', fontsize=9)

    ax3 = axes[1, 0]
    for idx, (method_name, result) in enumerate(results.items()):
        history = result['history']
        t_values = history['t']
        x_values = np.array(history['x'])
        
        if x_values.shape[1] >= 1:
            ax3.plot(t_values, x_values[:, 0], label=f"{method_name} - x₁", 
                    color=colors[idx % len(colors)], linewidth=1.5, alpha=0.8)
            if x_values.shape[1] >= 2:
                ax3.plot(t_values, x_values[:, 1], label=f"{method_name} - x₂",
                        color=colors[idx % len(colors)], linestyle='--', linewidth=1.5, alpha=0.8)

    ax3.set_xlabel('Time t', fontsize=11)
    ax3.set_ylabel('State x', fontsize=11)
    ax3.set_title('State Trajectory', fontsize=12)
    ax3.legend(loc='best', fontsize=8)
    ax3.grid(True, alpha=0.3)

    ax4 = axes[1, 1]
    for idx, (method_name, result) in enumerate(results.items()):
        history = result['history']
        t_values = history['t'][1:]
        error_values = history['error']
        
        if len(error_values) > 0:
            ax4.semilogy(t_values, error_values, label=method_name,
                        color=colors[idx % len(colors)], linewidth=1.5, alpha=0.8)
            ax4.scatter(t_values, error_values, color=colors[idx % len(colors)],
                       marker=markers[idx % len(markers)], s=15, alpha=0.6)

    ax4.set_xlabel('Time t', fontsize=11)
    ax4.set_ylabel('Local Truncation Error', fontsize=11)
    ax4.set_title('Error Evolution', fontsize=12)
    ax4.legend(loc='best', fontsize=9)
    ax4.grid(True, alpha=0.3, which='both')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_learning_curve(
    rewards: List[float],
    episode_lengths: Optional[List[int]] = None,
    window_size: int = 100,
    save_path: Optional[str] = None,
    show: bool = True,
) -> None:
    """
    绘制学习曲线
    """
    fig, axes = plt.subplots(1, 2 if episode_lengths else 1, figsize=(12 if episode_lengths else 6, 5))
    if episode_lengths:
        ax1, ax2 = axes
    else:
        ax1 = axes

    episodes = np.arange(1, len(rewards) + 1)
    
    ax1.plot(episodes, rewards, alpha=0.3, color='blue', label='Raw')
    
    if len(rewards) >= window_size:
        moving_avg = np.convolve(rewards, np.ones(window_size)/window_size, mode='valid')
        ax1.plot(episodes[window_size-1:], moving_avg, color='red', linewidth=2, 
                label=f'Moving Avg (window={window_size})')

    ax1.set_xlabel('Episode', fontsize=11)
    ax1.set_ylabel('Total Reward', fontsize=11)
    ax1.set_title('Learning Curve - Rewards', fontsize=12)
    ax1.legend(loc='best', fontsize=9)
    ax1.grid(True, alpha=0.3)

    if episode_lengths:
        ax2.plot(episodes, episode_lengths, alpha=0.3, color='green', label='Raw')
        
        if len(episode_lengths) >= window_size:
            moving_avg_len = np.convolve(episode_lengths, np.ones(window_size)/window_size, mode='valid')
            ax2.plot(episodes[window_size-1:], moving_avg_len, color='darkgreen', linewidth=2,
                    label=f'Moving Avg (window={window_size})')

        ax2.set_xlabel('Episode', fontsize=11)
        ax2.set_ylabel('Episode Length', fontsize=11)
        ax2.set_title('Learning Curve - Episode Length', fontsize=12)
        ax2.legend(loc='best', fontsize=9)
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Learning curve saved to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_rl_policy_evaluation(
    rl_results: Dict[str, Any],
    baseline_results: Dict[str, Dict[str, Any]],
    system_name: str = "Unknown System",
    save_path: Optional[str] = None,
    show: bool = True,
) -> None:
    """
    专门绘制RL策略与其他方法的对比
    """
    all_results = {'RL-SAC': rl_results, **baseline_results}
    
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(f"RL Policy Evaluation - {system_name}", fontsize=14, fontweight='bold')

    colors = {'RL-SAC': 'green', 'RL-TD3': 'purple', 'Fixed Step': 'blue', 'Adaptive': 'orange'}

    ax1 = axes[0]
    rl_history = rl_results['history']
    t_values = rl_history['t'][1:]
    dt_values = rl_history['dt']
    
    ax1.step(t_values, dt_values, where='post', color=colors.get('RL-SAC', 'green'), 
             linewidth=2, label='RL Policy')
    ax1.scatter(t_values, dt_values, color=colors.get('RL-SAC', 'green'), s=20, alpha=0.7)
    ax1.set_xlabel('Time t', fontsize=11)
    ax1.set_ylabel('Time Step Δt', fontsize=11)
    ax1.set_title('RL Policy: Δt vs Time', fontsize=12)
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')

    ax2 = axes[1]
    method_names = list(all_results.keys())
    x_pos = np.arange(len(method_names))
    
    error_ratios = []
    step_ratios = []
    
    fixed_error = all_results.get('Fixed Step', {}).get('total_error', 1.0)
    fixed_steps = all_results.get('Fixed Step', {}).get('total_steps', 1.0)
    
    for name in method_names:
        result = all_results[name]
        error_ratios.append(result['total_error'] / fixed_error if fixed_error > 0 else 1.0)
        step_ratios.append(result['total_steps'] / fixed_steps if fixed_steps > 0 else 1.0)

    width = 0.35
    bars1 = ax2.bar(x_pos - width/2, error_ratios, width, label='Error Ratio (vs Fixed)', 
                   color='skyblue', alpha=0.7)
    bars2 = ax2.bar(x_pos + width/2, step_ratios, width, label='Step Ratio (vs Fixed)',
                   color='coral', alpha=0.7)

    ax2.set_xlabel('Methods', fontsize=11)
    ax2.set_ylabel('Ratio (vs Fixed Step)', fontsize=11)
    ax2.set_title('Performance Comparison (Normalized)', fontsize=12)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(method_names, rotation=15, ha='right')
    ax2.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5)
    ax2.legend(loc='best', fontsize=9)
    ax2.grid(True, alpha=0.3, axis='y')

    ax3 = axes[2]
    for name, result in all_results.items():
        history = result['history']
        t_vals = history['t'][1:]
        errors = history['error']
        if len(errors) > 0:
            ax3.semilogy(t_vals, errors, label=name, 
                        color=colors.get(name, 'gray'), linewidth=1.5, alpha=0.8)

    ax3.set_xlabel('Time t', fontsize=11)
    ax3.set_ylabel('Local Truncation Error', fontsize=11)
    ax3.set_title('Error Comparison', fontsize=12)
    ax3.legend(loc='best', fontsize=9)
    ax3.grid(True, alpha=0.3, which='both')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"RL evaluation figure saved to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)


def print_summary_table(results: Dict[str, Dict[str, Any]]) -> None:
    """
    打印结果汇总表
    """
    print("\n" + "=" * 80)
    print("SUMMARY OF ODE SOLVER COMPARISON")
    print("=" * 80)
    print(f"{'Method':<20} {'Total Steps':<15} {'Total Error':<20} {'Avg Δt':<15}")
    print("-" * 80)
    
    for method_name, result in results.items():
        total_steps = result['total_steps']
        total_error = result['total_error']
        history = result['history']
        avg_dt = np.mean(history['dt']) if len(history['dt']) > 0 else 0
        
        print(f"{method_name:<20} {total_steps:<15} {total_error:<20.6e} {avg_dt:<15.6f}")
    
    print("=" * 80)
