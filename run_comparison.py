import sys
sys.path.insert(0, '/Users/haotianma/Documents/gsb_project/solo/1/stable-baselines3')

import numpy as np
import matplotlib
matplotlib.use('Agg')

from rl_solver.envs import ODESolverEnv, FixedStepSolver, AdaptiveStepSolver
from rl_solver.systems import (
    System, LinearSystem, NonlinearSystem, PendulumSystem, 
    VanDerPolSystem, LorenzSystem, LotkaVolterraSystem, DuffingSystem, RosslerSystem
)
from rl_solver.visualization import plot_comparison, plot_learning_curve, print_summary_table
from train_sac import train_sac, evaluate_sac
from train_td3 import train_td3, evaluate_td3


def run_comparison(
    system: System,
    x0: np.ndarray,
    t_final: float = 10.0,
    dt_fixed: float = 0.01,
    dt_min: float = 1e-4,
    dt_max: float = 0.5,
    lambda_penalty: float = 0.1,
    tolerance: float = 1e-6,
    method: str = "rk4",
    total_timesteps: int = 50000,
    train_rl: bool = True,
    save_plots: bool = True,
    show_plots: bool = False,
):
    """
    运行完整的对比实验：
    1. 固定步长求解器
    2. 自适应步长求解器（传统方法）
    3. SAC训练和评估
    4. TD3训练和评估（可选）
    """
    print("\n" + "=" * 80)
    print(f"RUNNING COMPARISON ON {system.name.upper()} SYSTEM")
    print("=" * 80)
    print(f"Initial state x0: {x0}")
    print(f"Final time t_final: {t_final}")
    print(f"Numerical method: {method.upper()}")

    results = {}

    print("\n" + "-" * 60)
    print("1. Running Fixed Step Solver...")
    print("-" * 60)
    fixed_solver = FixedStepSolver(
        system=system,
        x0=x0,
        dt=dt_fixed,
        t_final=t_final,
        method=method,
    )
    fixed_result = fixed_solver.solve()
    results["Fixed Step"] = fixed_result
    print(f"Fixed step (dt={dt_fixed}):")
    print(f"  Total steps: {fixed_result['total_steps']}")
    print(f"  Total error: {fixed_result['total_error']:.6e}")

    print("\n" + "-" * 60)
    print("2. Running Adaptive Step Solver (Traditional)...")
    print("-" * 60)
    adaptive_solver = AdaptiveStepSolver(
        system=system,
        x0=x0,
        t_final=t_final,
        dt_min=dt_min,
        dt_max=dt_max,
        tolerance=tolerance,
        method="rk45" if method.lower() == "rk4" else method,
        max_steps=10000,
    )
    adaptive_result = adaptive_solver.solve()
    results["Adaptive (Traditional)"] = adaptive_result
    print("Adaptive step (traditional):")
    print(f"  Total steps: {adaptive_result['total_steps']}")
    print(f"  Rejected steps: {adaptive_result['rejected_steps']}")
    print(f"  Total error: {adaptive_result['total_error']:.6e}")
    print(f"  Average dt: {np.mean(adaptive_result['history']['dt']):.6f}")

    sac_result = None
    td3_result = None

    if train_rl:
        print("\n" + "-" * 60)
        print("3. Training and Evaluating SAC...")
        print("-" * 60)
        sac_model, sac_rewards, sac_lengths = train_sac(
            system=system,
            x0=x0,
            t_final=t_final,
            dt_min=dt_min,
            dt_max=dt_max,
            lambda_penalty=lambda_penalty,
            method=method,
            total_timesteps=total_timesteps,
            save_path=f"sac_{system.name.lower()}",
            verbose=0,
        )

        if len(sac_rewards) > 0 and save_plots:
            plot_learning_curve(
                rewards=sac_rewards,
                episode_lengths=sac_lengths,
                save_path=f"sac_learning_{system.name.lower()}.png",
                show=False,
            )

        sac_result = evaluate_sac(
            model=sac_model,
            system=system,
            x0=x0,
            t_final=t_final,
            dt_min=dt_min,
            dt_max=dt_max,
            lambda_penalty=lambda_penalty,
            method=method,
        )
        results["RL-SAC"] = sac_result

        print("\n" + "-" * 60)
        print("4. Training and Evaluating TD3...")
        print("-" * 60)
        td3_model, td3_rewards, td3_lengths = train_td3(
            system=system,
            x0=x0,
            t_final=t_final,
            dt_min=dt_min,
            dt_max=dt_max,
            lambda_penalty=lambda_penalty,
            method=method,
            total_timesteps=total_timesteps,
            save_path=f"td3_{system.name.lower()}",
            verbose=0,
        )

        if len(td3_rewards) > 0 and save_plots:
            plot_learning_curve(
                rewards=td3_rewards,
                episode_lengths=td3_lengths,
                save_path=f"td3_learning_{system.name.lower()}.png",
                show=False,
            )

        td3_result = evaluate_td3(
            model=td3_model,
            system=system,
            x0=x0,
            t_final=t_final,
            dt_min=dt_min,
            dt_max=dt_max,
            lambda_penalty=lambda_penalty,
            method=method,
        )
        results["RL-TD3"] = td3_result

    print_summary_table(results)

    if save_plots:
        plot_comparison(
            results=results,
            system_name=system.name,
            save_path=f"comparison_{system.name.lower()}.png",
            show=show_plots,
        )
        print(f"\nComparison plot saved to: comparison_{system.name.lower()}.png")

    return results


def run_all_systems():
    """
    在多个测试系统上运行对比实验
    """
    print("\n" + "=" * 80)
    print("RUNNING COMPARISON ON MULTIPLE SYSTEMS")
    print("=" * 80)

    test_cases = [
        {
            "name": "Linear System",
            "system": LinearSystem(A=np.array([[-1.0]])),
            "x0": np.array([1.0]),
            "t_final": 5.0,
            "dt_fixed": 0.01,
        },
        {
            "name": "Logistic System",
            "system": NonlinearSystem(),
            "x0": np.array([0.1]),
            "t_final": 10.0,
            "dt_fixed": 0.01,
        },
        {
            "name": "Pendulum System",
            "system": PendulumSystem(),
            "x0": np.array([np.pi / 2, 0.0]),
            "t_final": 10.0,
            "dt_fixed": 0.01,
        },
        {
            "name": "Van der Pol Oscillator",
            "system": VanDerPolSystem(mu=1.0),
            "x0": np.array([1.0, 0.0]),
            "t_final": 10.0,
            "dt_fixed": 0.01,
        },
    ]

    all_results = {}

    for case in test_cases:
        print(f"\n\n{'#'*80}")
        print(f"# Testing: {case['name']}")
        print(f"{'#'*80}")

        try:
            results = run_comparison(
                system=case["system"],
                x0=case["x0"],
                t_final=case["t_final"],
                dt_fixed=case["dt_fixed"],
                dt_min=1e-4,
                dt_max=0.5,
                lambda_penalty=0.1,
                tolerance=1e-6,
                method="rk4",
                total_timesteps=30000,
                train_rl=True,
                save_plots=True,
                show_plots=False,
            )
            all_results[case["name"]] = results
        except Exception as e:
            print(f"Error in {case['name']}: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 80)
    print("ALL TESTS COMPLETED")
    print("=" * 80)

    return all_results


if __name__ == "__main__":
    print("=" * 80)
    print("RL Time Step Selection for ODE Solvers")
    print("=" * 80)
    print("""
This program compares different time step selection methods for ODE solvers:

1. Fixed Step Solver: Uses a constant time step
2. Adaptive Step Solver (Traditional): Uses classical error-based step control
3. RL-SAC: Soft Actor-Critic reinforcement learning
4. RL-TD3: Twin Delayed DDPG reinforcement learning

Key components:
- System: dx/dt = f(x) (various test systems available)
- State: [current x, previous error estimate, current time, steps taken]
- Action: time step Δt (continuous, log-scaled)
- Reward: -error - λ * steps (balance accuracy and efficiency)

Numerical methods available: Euler, RK2, RK4, RK45
    """)

    import argparse
    parser = argparse.ArgumentParser(description='RL Time Step Selection for ODE Solvers')
    parser.add_argument('--system', type=str, default='pendulum',
                       choices=['linear', 'logistic', 'pendulum', 'vanderpol', 'lorenz', 'all'],
                       help='Test system to use')
    parser.add_argument('--t_final', type=float, default=10.0,
                       help='Final integration time')
    parser.add_argument('--dt_fixed', type=float, default=0.01,
                       help='Fixed time step for baseline')
    parser.add_argument('--dt_min', type=float, default=1e-4,
                       help='Minimum time step')
    parser.add_argument('--dt_max', type=float, default=0.5,
                       help='Maximum time step')
    parser.add_argument('--lambda_penalty', type=float, default=0.1,
                       help='Step penalty coefficient in reward')
    parser.add_argument('--tolerance', type=float, default=1e-6,
                       help='Error tolerance for adaptive methods')
    parser.add_argument('--method', type=str, default='rk4',
                       choices=['euler', 'rk2', 'rk4', 'rk45'],
                       help='Numerical integration method')
    parser.add_argument('--timesteps', type=int, default=50000,
                       help='Total training timesteps for RL')
    parser.add_argument('--no_rl', action='store_true',
                       help='Skip RL training (only run baselines)')

    args = parser.parse_args()

    system_map = {
        'linear': (LinearSystem(A=np.array([[-1.0]])), np.array([1.0])),
        'logistic': (NonlinearSystem(), np.array([0.1])),
        'pendulum': (PendulumSystem(), np.array([np.pi / 2, 0.0])),
        'vanderpol': (VanDerPolSystem(mu=1.0), np.array([1.0, 0.0])),
        'lorenz': (LorenzSystem(), np.array([1.0, 1.0, 1.0])),
    }

    if args.system == 'all':
        run_all_systems()
    else:
        system, x0 = system_map[args.system]
        run_comparison(
            system=system,
            x0=x0,
            t_final=args.t_final,
            dt_fixed=args.dt_fixed,
            dt_min=args.dt_min,
            dt_max=args.dt_max,
            lambda_penalty=args.lambda_penalty,
            tolerance=args.tolerance,
            method=args.method,
            total_timesteps=args.timesteps,
            train_rl=not args.no_rl,
            save_plots=True,
            show_plots=False,
        )

    print("\nDone!")
