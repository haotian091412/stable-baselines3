import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import numpy as np
import json
from typing import Dict, Optional

from environment import RandomWalkEnv
from dp_solver import DPSolver
from rl_trainer import RLTrainer

app = Flask(__name__, static_folder='../frontend')
CORS(app)

global_env_config = {
    "dimension": 1,
    "start": None,
    "goal": None,
    "noise_scale": 0.1,
    "max_steps": 100,
    "goal_threshold": 0.5,
    "step_size": 1.0,
    "reward_goal": 10.0,
    "reward_step": -0.1,
    "reward_out_of_bounds": -5.0,
    "bounds": (-10.0, 10.0),
}

global_dp_solver: Optional[DPSolver] = None
global_rl_trainer: Optional[RLTrainer] = None


@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')


@app.route('/<path:path>')
def static_file(path):
    return send_from_directory(app.static_folder, path)


@app.route('/api/config', methods=['GET'])
def get_config():
    return jsonify(global_env_config)


@app.route('/api/config', methods=['POST'])
def update_config():
    global global_env_config
    global global_dp_solver
    global global_rl_trainer
    
    data = request.json
    global_env_config.update(data)
    
    global_dp_solver = None
    global_rl_trainer = None
    
    return jsonify({"status": "success", "config": global_env_config})


@app.route('/api/reset', methods=['POST'])
def reset():
    global global_env_config
    data = request.json or {}
    dim = data.get('dimension', 1)
    
    env = RandomWalkEnv(
        dimension=dim,
        start=global_env_config.get('start'),
        goal=global_env_config.get('goal'),
        noise_scale=global_env_config.get('noise_scale', 0.1),
        max_steps=global_env_config.get('max_steps', 100),
        goal_threshold=global_env_config.get('goal_threshold', 0.5),
        step_size=global_env_config.get('step_size', 1.0),
        reward_goal=global_env_config.get('reward_goal', 10.0),
        reward_step=global_env_config.get('reward_step', -0.1),
        reward_out_of_bounds=global_env_config.get('reward_out_of_bounds', -5.0),
        bounds=global_env_config.get('bounds', (-10.0, 10.0)),
    )
    
    obs, info = env.reset()
    
    return jsonify({
        "observation": obs.tolist(),
        "info": info,
        "start": env.start.tolist(),
        "goal": env.goal.tolist(),
    })


@app.route('/api/train/dp', methods=['POST'])
def train_dp():
    global global_dp_solver
    global global_env_config
    
    data = request.json or {}
    
    dim = global_env_config.get('dimension', 1)
    start = global_env_config.get('start')
    goal = global_env_config.get('goal')
    noise_scale = global_env_config.get('noise_scale', 0.1)
    step_size = global_env_config.get('step_size', 1.0)
    reward_goal = global_env_config.get('reward_goal', 10.0)
    reward_step = global_env_config.get('reward_step', -0.1)
    reward_out_of_bounds = global_env_config.get('reward_out_of_bounds', -5.0)
    bounds = global_env_config.get('bounds', (-10.0, 10.0))
    goal_threshold = global_env_config.get('goal_threshold', 0.5)
    gamma = data.get('gamma', 0.99)
    grid_size = data.get('grid_size', 41)
    tol = data.get('tol', 1e-6)
    max_iterations = data.get('max_iterations', 1000)
    
    if start is not None:
        start = np.array(start, dtype=np.float32)
    if goal is not None:
        goal = np.array(goal, dtype=np.float32)
    
    global_dp_solver = DPSolver(
        dimension=dim,
        start=start,
        goal=goal,
        noise_scale=noise_scale,
        step_size=step_size,
        reward_goal=reward_goal,
        reward_step=reward_step,
        reward_out_of_bounds=reward_out_of_bounds,
        bounds=bounds,
        goal_threshold=goal_threshold,
        gamma=gamma,
        grid_size=grid_size,
    )
    
    value_function, policy = global_dp_solver.value_iteration(tol=tol, max_iterations=max_iterations)
    
    policy_grid = global_dp_solver.get_policy_grid()
    
    return jsonify({
        "status": "success",
        "value_function": value_function.tolist() if dim == 1 else value_function.reshape(grid_size, grid_size).tolist(),
        "policy": policy.tolist() if dim == 1 else policy.reshape(grid_size, grid_size).tolist(),
        "policy_grid": policy_grid,
    })


@app.route('/api/train/dqn', methods=['POST'])
def train_dqn():
    global global_rl_trainer
    global global_env_config
    
    data = request.json or {}
    
    env_config = {
        "dimension": global_env_config.get('dimension', 1),
        "start": global_env_config.get('start'),
        "goal": global_env_config.get('goal'),
        "noise_scale": global_env_config.get('noise_scale', 0.1),
        "max_steps": global_env_config.get('max_steps', 100),
        "goal_threshold": global_env_config.get('goal_threshold', 0.5),
        "step_size": global_env_config.get('step_size', 1.0),
        "reward_goal": global_env_config.get('reward_goal', 10.0),
        "reward_step": global_env_config.get('reward_step', -0.1),
        "reward_out_of_bounds": global_env_config.get('reward_out_of_bounds', -5.0),
        "bounds": global_env_config.get('bounds', (-10.0, 10.0)),
    }
    
    if global_rl_trainer is None:
        global_rl_trainer = RLTrainer(env_config=env_config)
    else:
        global_rl_trainer.env_config = env_config
        global_rl_trainer._create_env()
    
    total_timesteps = data.get('total_timesteps', 30000)
    learning_rate = data.get('learning_rate', 1e-4)
    gamma = data.get('gamma', 0.99)
    
    model = global_rl_trainer.train_dqn(
        total_timesteps=total_timesteps,
        learning_rate=learning_rate,
        gamma=gamma,
        verbose=0,
    )
    
    evaluation = global_rl_trainer.evaluate_policy('dqn', n_eval_episodes=10)
    
    return jsonify({
        "status": "success",
        "model": "DQN",
        "evaluation": evaluation,
    })


@app.route('/api/train/a2c', methods=['POST'])
def train_a2c():
    global global_rl_trainer
    global global_env_config
    
    data = request.json or {}
    
    env_config = {
        "dimension": global_env_config.get('dimension', 1),
        "start": global_env_config.get('start'),
        "goal": global_env_config.get('goal'),
        "noise_scale": global_env_config.get('noise_scale', 0.1),
        "max_steps": global_env_config.get('max_steps', 100),
        "goal_threshold": global_env_config.get('goal_threshold', 0.5),
        "step_size": global_env_config.get('step_size', 1.0),
        "reward_goal": global_env_config.get('reward_goal', 10.0),
        "reward_step": global_env_config.get('reward_step', -0.1),
        "reward_out_of_bounds": global_env_config.get('reward_out_of_bounds', -5.0),
        "bounds": global_env_config.get('bounds', (-10.0, 10.0)),
    }
    
    if global_rl_trainer is None:
        global_rl_trainer = RLTrainer(env_config=env_config)
    else:
        global_rl_trainer.env_config = env_config
        global_rl_trainer._create_env()
    
    total_timesteps = data.get('total_timesteps', 30000)
    learning_rate = data.get('learning_rate', 7e-4)
    gamma = data.get('gamma', 0.99)
    
    model = global_rl_trainer.train_a2c(
        total_timesteps=total_timesteps,
        learning_rate=learning_rate,
        gamma=gamma,
        verbose=0,
    )
    
    evaluation = global_rl_trainer.evaluate_policy('a2c', n_eval_episodes=10)
    
    return jsonify({
        "status": "success",
        "model": "A2C",
        "evaluation": evaluation,
    })


@app.route('/api/policy/dp', methods=['GET'])
def get_dp_policy():
    global global_dp_solver
    
    if global_dp_solver is None:
        return jsonify({"error": "DP solver not trained"}), 400
    
    policy_grid = global_dp_solver.get_policy_grid()
    
    return jsonify(policy_grid)


@app.route('/api/policy/dqn', methods=['GET'])
def get_dqn_policy():
    global global_rl_trainer
    global global_env_config
    
    if global_rl_trainer is None or global_rl_trainer.dqn_model is None:
        return jsonify({"error": "DQN model not trained"}), 400
    
    dimension = global_env_config.get('dimension', 1)
    bounds = global_env_config.get('bounds', (-10.0, 10.0))
    
    policy_grid = global_rl_trainer.get_policy_grid(
        'dqn',
        grid_size=20,
        bounds=bounds,
        dimension=dimension,
    )
    
    return jsonify(policy_grid)


@app.route('/api/policy/a2c', methods=['GET'])
def get_a2c_policy():
    global global_rl_trainer
    global global_env_config
    
    if global_rl_trainer is None or global_rl_trainer.a2c_model is None:
        return jsonify({"error": "A2C model not trained"}), 400
    
    dimension = global_env_config.get('dimension', 1)
    bounds = global_env_config.get('bounds', (-10.0, 10.0))
    
    policy_grid = global_rl_trainer.get_policy_grid(
        'a2c',
        grid_size=20,
        bounds=bounds,
        dimension=dimension,
    )
    
    return jsonify(policy_grid)


@app.route('/api/run/<policy_type>', methods=['POST'])
def run_episode(policy_type):
    global global_env_config
    global global_rl_trainer
    global global_dp_solver
    
    data = request.json or {}
    max_steps = data.get('max_steps', global_env_config.get('max_steps', 100))
    
    env = RandomWalkEnv(
        dimension=global_env_config.get('dimension', 1),
        start=global_env_config.get('start'),
        goal=global_env_config.get('goal'),
        noise_scale=global_env_config.get('noise_scale', 0.1),
        max_steps=max_steps,
        goal_threshold=global_env_config.get('goal_threshold', 0.5),
        step_size=global_env_config.get('step_size', 1.0),
        reward_goal=global_env_config.get('reward_goal', 10.0),
        reward_step=global_env_config.get('reward_step', -0.1),
        reward_out_of_bounds=global_env_config.get('reward_out_of_bounds', -5.0),
        bounds=global_env_config.get('bounds', (-10.0, 10.0)),
    )
    
    obs, _ = env.reset()
    done = False
    truncated = False
    total_reward = 0.0
    steps = 0
    trajectory = [obs.tolist()]
    rewards = []
    actions = []
    
    while not done and not truncated and steps < max_steps:
        if policy_type == 'random':
            action = env.action_space.sample()
        elif policy_type == 'dp':
            if global_dp_solver is None:
                return jsonify({"error": "DP solver not trained"}), 400
            action = global_dp_solver.get_action(obs)
        elif policy_type == 'dqn':
            if global_rl_trainer is None or global_rl_trainer.dqn_model is None:
                return jsonify({"error": "DQN model not trained"}), 400
            action = global_rl_trainer.get_dqn_action(obs)
        elif policy_type == 'a2c':
            if global_rl_trainer is None or global_rl_trainer.a2c_model is None:
                return jsonify({"error": "A2C model not trained"}), 400
            action = global_rl_trainer.get_a2c_action(obs)
        else:
            return jsonify({"error": f"Unknown policy type: {policy_type}"}), 400
        
        obs, reward, done, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
        trajectory.append(obs.tolist())
        rewards.append(float(reward))
        actions.append(int(action))
    
    return jsonify({
        "trajectory": trajectory,
        "total_reward": float(total_reward),
        "steps": steps,
        "success": done and not truncated,
        "rewards": rewards,
        "actions": actions,
        "start": env.start.tolist(),
        "goal": env.goal.tolist(),
        "bounds": env.bounds,
    })


@app.route('/api/compare', methods=['POST'])
def compare_policies():
    global global_dp_solver
    global global_rl_trainer
    global global_env_config
    
    data = request.json or {}
    policy_type = data.get('policy_type', 'dqn')
    num_samples = data.get('num_samples', 100)
    
    if global_dp_solver is None:
        return jsonify({"error": "DP solver not trained"}), 400
    
    if policy_type == 'dqn':
        if global_rl_trainer is None or global_rl_trainer.dqn_model is None:
            return jsonify({"error": "DQN model not trained"}), 400
        policy_func = global_rl_trainer.get_dqn_action
    elif policy_type == 'a2c':
        if global_rl_trainer is None or global_rl_trainer.a2c_model is None:
            return jsonify({"error": "A2C model not trained"}), 400
        policy_func = global_rl_trainer.get_a2c_action
    else:
        return jsonify({"error": f"Unknown policy type: {policy_type}"}), 400
    
    comparison = global_dp_solver.compare_with_policy(policy_func, num_samples=num_samples)
    
    return jsonify(comparison)


@app.route('/api/status', methods=['GET'])
def get_status():
    global global_dp_solver
    global global_rl_trainer
    
    return jsonify({
        "dp_trained": global_dp_solver is not None and global_dp_solver.policy is not None,
        "dqn_trained": global_rl_trainer is not None and global_rl_trainer.dqn_model is not None,
        "a2c_trained": global_rl_trainer is not None and global_rl_trainer.a2c_model is not None,
        "config": global_env_config,
    })


if __name__ == '__main__':
    print("Starting Random Walk Control Policy Comparison Server...")
    print("Frontend: http://localhost:5001/")
    print("API: http://localhost:5001/api/")
    app.run(debug=True, host='0.0.0.0', port=5001)
