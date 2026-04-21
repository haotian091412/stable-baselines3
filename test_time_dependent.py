import sys
sys.path.insert(0, '/Users/haotianma/Documents/gsb_project/solo/1/stable-baselines3')

import numpy as np

print("=" * 80)
print("Testing ODE Solver with Time-Dependent Systems")
print("=" * 80)

print("\n1. Testing System modules with time parameter...")
from rl_solver.systems import (
    LinearSystem, NonlinearSystem, PendulumSystem, 
    VanDerPolSystem, LorenzSystem, LotkaVolterraSystem, 
    DuffingSystem, RosslerSystem
)

x0 = np.array([1.0])
linear_sys = LinearSystem()
for t in [0.0, 0.5, 1.0, 2.0]:
    f = linear_sys(x0, t)
    print(f"  LinearSystem at t={t}: f={f}")

print("\n  Testing DuffingSystem (non-autonomous, time-dependent)...")
duffing_sys = DuffingSystem()
x0_duffing = np.array([1.0, 0.0])
for t in [0.0, 0.5, 1.0, np.pi/1.2, 2.0]:
    f = duffing_sys(x0_duffing, t)
    expected_cos = np.cos(duffing_sys.omega * t)
    print(f"  DuffingSystem at t={t:.4f} (cos(ωt)={expected_cos:.4f}): f={f}")

print("\n2. Testing Numerical Methods with time parameter...")
from rl_solver.envs import EulerMethod, RK2Method, RK4Method, RK45Method

methods = [
    ("Euler", EulerMethod()),
    ("RK2", RK2Method()),
    ("RK4", RK4Method()),
    ("RK45", RK45Method()),
]

x_test = np.array([1.0, 0.0])
dt = 0.1

print("\n  Testing on DuffingSystem (time-dependent)...")
for name, method in methods:
    for t in [0.0, 0.5, 1.0]:
        x_next, error = method.step(
            lambda x_val, t_val: duffing_sys(x_val, t_val),
            x_test, dt, t
        )
        print(f"    {name} at t={t}: x_next={x_next}, error={error:.2e}")

print("\n3. Testing Solvers with time-dependent systems...")
from rl_solver.envs import ODESolverEnv, FixedStepSolver, AdaptiveStepSolver

print("\n  Testing FixedStepSolver on DuffingSystem...")
fixed_solver = FixedStepSolver(
    system=duffing_sys,
    x0=x0_duffing,
    dt=0.01,
    t_final=1.0,
    method="rk4"
)
fixed_result = fixed_solver.solve()
print(f"    Fixed Step: steps={fixed_result['total_steps']}, error={fixed_result['total_error']:.2e}")

print("\n  Testing AdaptiveStepSolver on DuffingSystem...")
adaptive_solver = AdaptiveStepSolver(
    system=duffing_sys,
    x0=x0_duffing,
    t_final=1.0,
    dt_min=1e-4,
    dt_max=0.5,
    tolerance=1e-6,
    method="rk45"
)
adaptive_result = adaptive_solver.solve()
print(f"    Adaptive: steps={adaptive_result['total_steps']}, error={adaptive_result['total_error']:.2e}")

print("\n4. Testing RL Environment with DuffingSystem...")
env = ODESolverEnv(
    system=duffing_sys,
    x0=x0_duffing,
    t_final=1.0,
    dt_min=1e-4,
    dt_max=0.5,
    lambda_penalty=0.1,
    method="rk4"
)

obs, info = env.reset()
print(f"    Observation space shape: {env.observation_space.shape}")
print(f"    Action space shape: {env.action_space.shape}")

action = np.array([0.0])
obs_next, reward, terminated, truncated, info = env.step(action)
print(f"    Step: reward={reward:.4f}, dt={info['dt']:.4f}, error={info['local_error']:.2e}")
print(f"    Current time: {info['current_t']}")

print("\n5. Testing time-dependent correctness...")
print("\n  Verifying that DuffingSystem returns different values at different times...")
f_t0 = duffing_sys(x0_duffing, 0.0)
f_t1 = duffing_sys(x0_duffing, np.pi / duffing_sys.omega)
print(f"    At t=0: f={f_t0}")
print(f"    At t=π/ω: f={f_t1}")
print(f"    Are they different? {not np.allclose(f_t0, f_t1)}")

print("\n6. Testing with Stable-Baselines3...")
try:
    from stable_baselines3 import SAC
    
    test_env = ODESolverEnv(
        system=duffing_sys,
        x0=x0_duffing,
        t_final=0.5,
        dt_min=1e-4,
        dt_max=0.5,
        lambda_penalty=0.1,
        method="rk4"
    )
    
    model = SAC(
        "MlpPolicy",
        test_env,
        verbose=0,
        learning_rate=3e-4,
        buffer_size=1000,
        batch_size=32,
    )
    
    model.learn(total_timesteps=50, progress_bar=False)
    print(f"    SAC training (short) completed on DuffingSystem")
    
    obs, _ = test_env.reset()
    action, _ = model.predict(obs, deterministic=True)
    print(f"    SAC prediction: action={action}")
    
except Exception as e:
    print(f"    Warning: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 80)
print("All tests completed!")
print("=" * 80)
