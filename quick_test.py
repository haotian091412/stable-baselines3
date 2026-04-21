import sys
sys.path.insert(0, '/Users/haotianma/Documents/gsb_project/solo/1/stable-baselines3')

import numpy as np
import matplotlib
matplotlib.use('Agg')

from rl_solver.envs import ODESolverEnv, FixedStepSolver, AdaptiveStepSolver
from rl_solver.systems import LinearSystem, NonlinearSystem, PendulumSystem, VanDerPolSystem
from rl_solver.visualization import plot_comparison, print_summary_table

print("=" * 80)
print("Quick Comparison Test (Baseline Methods Only)")
print("=" * 80)

test_cases = [
    {
        "name": "Linear System",
        "system": LinearSystem(A=np.array([[-1.0]])),
        "x0": np.array([1.0]),
        "t_final": 5.0,
        "dt_fixed": 0.05,
    },
    {
        "name": "Pendulum System",
        "system": PendulumSystem(),
        "x0": np.array([np.pi / 4, 0.0]),
        "t_final": 5.0,
        "dt_fixed": 0.01,
    },
]

for case in test_cases:
    print(f"\n\n{'#'*80}")
    print(f"# Testing: {case['name']}")
    print(f"{'#'*80}")

    results = {}

    print("\n1. Running Fixed Step Solver...")
    fixed_solver = FixedStepSolver(
        system=case["system"],
        x0=case["x0"],
        dt=case["dt_fixed"],
        t_final=case["t_final"],
        method="rk4",
    )
    fixed_result = fixed_solver.solve()
    results["Fixed Step"] = fixed_result
    print(f"   Steps: {fixed_result['total_steps']}, Error: {fixed_result['total_error']:.6e}")

    print("\n2. Running Adaptive Step Solver (Traditional)...")
    adaptive_solver = AdaptiveStepSolver(
        system=case["system"],
        x0=case["x0"],
        t_final=case["t_final"],
        dt_min=1e-4,
        dt_max=0.5,
        tolerance=1e-6,
        method="rk45",
        max_steps=10000,
    )
    adaptive_result = adaptive_solver.solve()
    results["Adaptive (Traditional)"] = adaptive_result
    print(f"   Steps: {adaptive_result['total_steps']}, Error: {adaptive_result['total_error']:.6e}")

    print_summary_table(results)

    filename = case['name'].lower().replace(' ', '_')
    plot_comparison(
        results=results,
        system_name=case["name"],
        save_path=f"comparison_{filename}.png",
        show=False,
    )
    print(f"\nPlot saved to: comparison_{filename}.png")

print("\n" + "=" * 80)
print("Quick Test Completed!")
print("=" * 80)
