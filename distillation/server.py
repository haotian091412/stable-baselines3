"""Flask Web Server for Policy Distillation Tool."""
import json
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory
from flask_cors import CORS

from .distiller import PolicyDistiller
from .trainer import TeacherTrainer


def convert_to_json_serializable(obj: Any) -> Any:
    """Convert numpy types and other non-serializable objects to native Python types."""
    if isinstance(obj, dict):
        return {k: convert_to_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_json_serializable(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(convert_to_json_serializable(item) for item in obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.int64, np.int32, np.int16, np.int8)):
        return int(obj)
    elif isinstance(obj, (np.float64, np.float32, np.float16)):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    return obj


@dataclass
class TrainingState:
    """State container for training progress."""
    is_training: bool = False
    current_phase: str = "idle"
    progress: float = 0.0
    message: str = ""
    teacher_rewards: List[Dict] = field(default_factory=list)
    student_rewards: List[Dict] = field(default_factory=list)
    loss_history: List[Dict] = field(default_factory=list)
    action_comparisons: List[Dict] = field(default_factory=list)
    teacher_eval_reward: Optional[float] = None
    student_eval_reward: Optional[float] = None
    teacher_params: int = 0
    student_params: int = 0
    model_sizes: Dict = field(default_factory=dict)


app = Flask(__name__, 
            static_folder='static',
            template_folder='templates')
CORS(app)

training_state = TrainingState()
trainer: Optional[TeacherTrainer] = None
distiller: Optional[PolicyDistiller] = None
training_thread: Optional[threading.Thread] = None


def run_full_pipeline(config: Dict):
    """Run the full distillation pipeline in a background thread."""
    global trainer, distiller, training_state
    
    try:
        training_state.is_training = True
        training_state.current_phase = "initializing"
        training_state.progress = 0.0
        training_state.message = "Initializing training..."
        
        env_id = config.get("env_id", "CartPole-v1")
        algo = config.get("algorithm", "PPO")
        
        teacher_timesteps = int(config.get("teacher_timesteps", 50000))
        teacher_lr = float(config.get("teacher_learning_rate", 3e-4))
        teacher_net_arch = [int(x) for x in config.get("teacher_net_arch", "256,256").split(",")]
        
        demo_timesteps = int(config.get("demo_timesteps", 10000))
        student_epochs = int(config.get("student_epochs", 100))
        student_batch_size = int(config.get("student_batch_size", 64))
        student_lr = float(config.get("student_learning_rate", 1e-3))
        student_net_arch = [int(x) for x in config.get("student_net_arch", "64,64").split(",")]
        loss_type = config.get("loss_type", "MSE")
        
        training_state.current_phase = "teacher_training"
        training_state.message = f"Training teacher model ({algo}) on {env_id}..."
        
        trainer = TeacherTrainer(
            env_id=env_id,
            algo=algo,
            n_envs=4,
            log_dir="./logs",
        )
        
        def teacher_progress_callback(info: Dict):
            training_state.progress = info.get("progress", 0) * 0.4
            training_state.message = f"Training teacher: {int(info.get('timesteps', 0))}/{info.get('total_timesteps', teacher_timesteps)} steps"
        
        teacher_model, teacher_rewards = trainer.train(
            total_timesteps=teacher_timesteps,
            policy_kwargs={"net_arch": teacher_net_arch},
            learning_rate=teacher_lr,
            progress_callback=teacher_progress_callback,
        )
        
        training_state.teacher_rewards = teacher_rewards
        
        training_state.current_phase = "teacher_evaluation"
        training_state.progress = 0.42
        training_state.message = "Evaluating teacher model..."
        
        teacher_mean_reward, teacher_std_reward = trainer.evaluate(n_eval_episodes=5)
        training_state.teacher_eval_reward = float(teacher_mean_reward)
        
        teacher_params = sum(p.numel() for p in teacher_model.policy.parameters())
        training_state.teacher_params = int(teacher_params)
        
        training_state.current_phase = "collecting_demos"
        training_state.progress = 0.45
        training_state.message = "Collecting demonstrations from teacher..."
        
        distiller = PolicyDistiller(
            teacher_model=teacher_model,
            env_id=env_id,
            log_dir="./logs",
        )
        
        demonstrations = distiller.collect_demonstrations(
            n_timesteps=demo_timesteps,
            deterministic=True,
        )
        
        training_state.current_phase = "student_training"
        training_state.progress = 0.5
        training_state.message = "Creating and training student model..."
        
        distiller.create_student(
            net_arch=student_net_arch,
        )
        
        student_size = distiller.get_student_size()
        training_state.student_params = int(student_size["params"])
        training_state.model_sizes = {
            "teacher": {"params": int(teacher_params), "net_arch": teacher_net_arch},
            "student": {"params": int(student_size["params"]), "net_arch": student_net_arch},
        }
        
        def student_progress_callback(info: Dict):
            training_state.progress = 0.5 + info.get("progress", 0) * 0.45
            training_state.message = f"Training student: Epoch {info.get('epoch', 0)}/{info.get('total_epochs', student_epochs)}, Loss: {info.get('loss', 0):.6f}"
        
        student_model, loss_history = distiller.train_student(
            demonstrations=demonstrations,
            n_epochs=student_epochs,
            batch_size=student_batch_size,
            learning_rate=student_lr,
            loss_type=loss_type,
            progress_callback=student_progress_callback,
        )
        
        training_state.loss_history = loss_history
        
        training_state.current_phase = "student_evaluation"
        training_state.progress = 0.95
        training_state.message = "Evaluating student model..."
        
        student_mean_reward, student_std_reward = distiller.evaluate_student(n_eval_episodes=5)
        training_state.student_eval_reward = float(student_mean_reward)
        
        training_state.current_phase = "action_comparison"
        training_state.progress = 0.98
        training_state.message = "Comparing teacher vs student actions..."
        
        action_comparisons = distiller.compare_actions(n_steps=100, deterministic=True)
        training_state.action_comparisons = action_comparisons
        
        training_state.current_phase = "completed"
        training_state.progress = 1.0
        training_state.message = f"Distillation completed! Teacher: {teacher_mean_reward:.1f} reward, Student: {student_mean_reward:.1f} reward"
        training_state.is_training = False
        
    except Exception as e:
        training_state.message = f"Error: {str(e)}"
        training_state.is_training = False
        print(f"Training error: {e}")
        import traceback
        traceback.print_exc()


@app.route('/')
def index():
    """Serve the main page."""
    return render_template('index.html')


@app.route('/api/status', methods=['GET'])
def get_status():
    """Get current training status."""
    return jsonify({
        "is_training": training_state.is_training,
        "current_phase": training_state.current_phase,
        "progress": training_state.progress,
        "message": training_state.message,
        "teacher_eval_reward": training_state.teacher_eval_reward,
        "student_eval_reward": training_state.student_eval_reward,
        "teacher_params": training_state.teacher_params,
        "student_params": training_state.student_params,
        "model_sizes": training_state.model_sizes,
    })


@app.route('/api/teacher_rewards', methods=['GET'])
def get_teacher_rewards():
    """Get teacher training rewards."""
    return jsonify({
        "rewards": convert_to_json_serializable(training_state.teacher_rewards),
    })


@app.route('/api/student_rewards', methods=['GET'])
def get_student_rewards():
    """Get student evaluation rewards."""
    return jsonify({
        "rewards": convert_to_json_serializable(training_state.student_rewards),
    })


@app.route('/api/loss_history', methods=['GET'])
def get_loss_history():
    """Get student training loss history."""
    return jsonify({
        "losses": convert_to_json_serializable(training_state.loss_history),
    })


@app.route('/api/action_comparisons', methods=['GET'])
def get_action_comparisons():
    """Get action comparisons between teacher and student."""
    return jsonify({
        "comparisons": convert_to_json_serializable(training_state.action_comparisons),
    })


@app.route('/api/start_training', methods=['POST'])
def start_training():
    """Start the distillation training pipeline."""
    global training_thread, training_state
    
    if training_state.is_training:
        return jsonify({
            "success": False,
            "message": "Training is already in progress."
        })
    
    config = request.json or {}
    
    training_state.teacher_rewards = []
    training_state.student_rewards = []
    training_state.loss_history = []
    training_state.action_comparisons = []
    training_state.teacher_eval_reward = None
    training_state.student_eval_reward = None
    
    training_thread = threading.Thread(
        target=run_full_pipeline,
        args=(config,),
        daemon=True
    )
    training_thread.start()
    
    return jsonify({
        "success": True,
        "message": "Training started successfully."
    })


@app.route('/api/stop_training', methods=['POST'])
def stop_training():
    """Stop the training (not implemented gracefully yet)."""
    global training_state
    training_state.is_training = False
    training_state.message = "Training stopped by user."
    return jsonify({
        "success": True,
        "message": "Training stop requested."
    })


@app.route('/api/environments', methods=['GET'])
def get_environments():
    """Get list of available environments."""
    common_envs = [
        {"id": "CartPole-v1", "type": "discrete", "description": "Classic control - Balance a pole on a cart"},
        {"id": "Acrobot-v1", "type": "discrete", "description": "Classic control - Swing up a two-link robot"},
        {"id": "MountainCar-v0", "type": "discrete", "description": "Classic control - Drive a car up a hill"},
        {"id": "Pendulum-v1", "type": "continuous", "description": "Classic control - Swing up and balance a pendulum"},
        {"id": "LunarLander-v2", "type": "discrete", "description": "Box2D - Land a spacecraft on the moon"},
        {"id": "BipedalWalker-v3", "type": "continuous", "description": "Box2D - Control a 2D bipedal robot"},
    ]
    return jsonify({
        "environments": common_envs
    })


def create_directories():
    """Create necessary directories."""
    static_dir = os.path.join(os.path.dirname(__file__), 'static')
    templates_dir = os.path.join(os.path.dirname(__file__), 'templates')
    logs_dir = os.path.join(os.path.dirname(__file__), '..', 'logs')
    
    os.makedirs(static_dir, exist_ok=True)
    os.makedirs(templates_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)


if __name__ == '__main__':
    create_directories()
    print("=" * 60)
    print("Policy Distillation Tool for Stable-Baselines3")
    print("=" * 60)
    print(f"Server starting at: http://localhost:8765")
    print("=" * 60)
    app.run(host='0.0.0.0', port=8765, debug=False, threaded=True)
