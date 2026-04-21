import sys
sys.path.insert(0, '/Users/haotianma/Documents/gsb_project/solo/1/stable-baselines3')

import numpy as np

print("=" * 60)
print("Testing ODE Solver Components")
print("=" * 60)

print("\n1. Testing System modules...")
from rl_solver.systems import (
    LinearSystem, NonlinearSystem, PendulumSystem, 
    VanDerPolSystem, LorenzSystem, LotkaVolterraSystem, 
    DuffingSystem, RosslerSystem
)

systems = [
    ("Linear", LinearSystem(A=np.array([[-1.0]])), np.array([1.0])),
    ("Logistic", NonlinearSystem(), np.array([0.1])),
    ("Pendulum", PendulumSystem(), np.array([np.pi/2, 0.0])),
    ("Van der Pol", VanDerPolSystem(), np.array([1.0, 0.0])),
    ("Lotka-Volterra", LotkaVolterraSystem(), np.array([1.0, 1.0])),
    ("Duffing", DuffingSystem(), np.array([1.0, 0.0])),
]

for name, system, x0 in systems:
    try:
        f = system(x0)
        jac = system.jacobian(x0)
        exact = system.exact_solution(x0, 1.0)
        print(f"  ✓ {name}: state_dim={system.state_dim}, f={f.flatten()[:3]}, exact_ok=True")
    except Exception as e:
        print(f"  ✗ {name}: Error - {e}")

print("\n2. Testing Numerical Methods...")
from rl_solver.envs import EulerMethod, RK2Method, RK4Method, RK45Method

methods = [
    ("Euler", EulerMethod()),
    ("RK2", RK2Method()),
    ("RK4", RK4Method()),
    ("RK45", RK45Method()),
]

test_system = LinearSystem(A=np.array([[-1.0]]))
x0 = np.array([1.0])
dt = 0.01

for name, method in methods:
    try:
        x_next, error = method.step(test_system, x0, dt)
        print(f"  ✓ {name}: x_next={x_next}, error={error:.2e}")
    except Exception as e:
        print(f"  ✗ {name}: Error - {e}")

print("\n3. Testing Solvers (Fixed Step and Adaptive)...")
from rl_solver.envs import FixedStepSolver, AdaptiveStepSolver

test_system = PendulumSystem()
x0 = np.array([np.pi/2, 0.0])
t_final = 2.0

try:
    fixed_solver = FixedStepSolver(
        system=test_system,
        x0=x0,
        dt=0.01,
        t_final=t_final,
        method="rk4"
    )
    fixed_result = fixed_solver.solve()
    print(f"  ✓ Fixed Step: steps={fixed_result['total_steps']}, error={fixed_result['total_error']:.2e}")
except Exception as e:
    print(f"  ✗ Fixed Step: Error - {e}")
    import traceback
    traceback.print_exc()

try:
    adaptive_solver = AdaptiveStepSolver(
        system=test_system,
        x0=x0,
        t_final=t_final,
        dt_min=1e-4,
        dt_max=0.5,
        tolerance=1e-6,
        method="rk45"
    )
    adaptive_result = adaptive_solver.solve()
    print(f"  ✓ Adaptive: steps={adaptive_result['total_steps']}, error={adaptive_result['total_error']:.2e}")
except Exception as e:
    print(f"  ✗ Adaptive: Error - {e}")
    import traceback
    traceback.print_exc()

print("\n4. Testing RL Environment...")
from rl_solver.envs import ODESolverEnv

try:
    env = ODESolverEnv(
        system=test_system,
        x0=x0,
        t_final=t_final,
        dt_min=1e-4,
        dt_max=0.5,
        lambda_penalty=0.1,
        method="rk4"
    )
    
    obs, info = env.reset()
    print(f"  ✓ Observation space shape: {env.observation_space.shape}")
    print(f"  ✓ Action space shape: {env.action_space.shape}")
    print(f"  ✓ Initial observation: {obs[:5]}...")
    
    action = np.array([0.0])
    obs_next, reward, terminated, truncated, info = env.step(action)
    print(f"  ✓ Step: reward={reward:.4f}, dt={info['dt']:.4f}, error={info['local_error']:.2e}")
    
    print(f"  ✓ Environment working correctly!")
except Exception as e:
    print(f"  ✗ RL Environment: Error - {e}")
    import traceback
    traceback.print_exc()

print("\n5. Testing Stable-Baselines3 Integration...")
try:
    from stable_baselines3 import SAC, TD3
    print(f"  ✓ SAC and TD3 available")
    
    test_env = ODESolverEnv(
        system=LinearSystem(A=np.array([[-1.0]])),
        x0=np.array([1.0]),
        t_final=1.0,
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
    
    model.learn(total_timesteps=100, progress_bar=False)
    print(f"  ✓ SAC training (short) completed")
    
    obs, _ = test_env.reset()
    action, _ = model.predict(obs, deterministic=True)
    print(f"  ✓ SAC prediction: action={action}")
    
except Exception as e:
    print(f"  ✗ Stable-Baselines3 Integration: Error - {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("All tests completed!")
print("=" * 60)
