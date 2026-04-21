import os
import sys
import threading
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from dataclasses import asdict
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from multi_objective.trainer import MultiObjectiveTrainer, TrainingResult

app = Flask(__name__)
CORS(app)

trainer: Optional[MultiObjectiveTrainer] = None
training_status = {"status": "idle", "progress": 0, "message": "Ready"}
training_thread: Optional[threading.Thread] = None
cached_results = None

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


@app.route("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/<path:path>")
def static_files(path):
    return send_from_directory(STATIC_DIR, path)


@app.route("/api/status", methods=["GET"])
def get_status():
    return jsonify(training_status)


@app.route("/api/train", methods=["POST"])
def start_training():
    global trainer, training_thread, training_status
    
    if training_status["status"] == "training":
        return jsonify({"error": "Training already in progress"}), 400
    
    data = request.get_json() or {}
    algorithm = data.get("algorithm", "PPO")
    total_timesteps = data.get("total_timesteps", 5000)
    n_weights = data.get("n_weights", 15)
    custom_weights = data.get("weights", None)
    
    trainer = MultiObjectiveTrainer(
        algorithm=algorithm,
        total_timesteps=total_timesteps,
        verbose=1,
    )
    
    training_status = {
        "status": "training",
        "progress": 0,
        "message": f"Starting training with {algorithm}..."
    }
    
    def train_worker():
        global training_status, cached_results
        try:
            weights = None
            if custom_weights:
                weights = [(w["w1"], w["w2"]) for w in custom_weights]
            
            trainer.train_multiple_weights(weights=weights, n_weights=n_weights)
            
            cached_results = {
                "results": trainer.get_results_as_dict(),
                "pareto_front": trainer.get_pareto_front_as_dict(),
                "algorithm": trainer.algorithm,
            }
            
            training_status = {
                "status": "completed",
                "progress": 100,
                "message": "Training completed successfully!"
            }
        except Exception as e:
            training_status = {
                "status": "error",
                "progress": 0,
                "message": f"Error: {str(e)}"
            }
    
    training_thread = threading.Thread(target=train_worker)
    training_thread.start()
    
    return jsonify({"message": "Training started", "algorithm": algorithm})


@app.route("/api/results", methods=["GET"])
def get_results():
    global trainer, cached_results
    
    if cached_results:
        return jsonify(cached_results)
    
    if trainer and trainer.results:
        return jsonify({
            "results": trainer.get_results_as_dict(),
            "pareto_front": trainer.get_pareto_front_as_dict(),
            "algorithm": trainer.algorithm,
        })
    
    return jsonify({"error": "No results available. Please train first."}), 404


@app.route("/api/pareto", methods=["GET"])
def get_pareto():
    global trainer, cached_results
    
    if cached_results:
        return jsonify({"pareto_front": cached_results["pareto_front"]})
    
    if trainer and trainer.pareto_front:
        return jsonify({"pareto_front": trainer.get_pareto_front_as_dict()})
    
    return jsonify({"error": "No Pareto front available"}), 404


@app.route("/api/closest", methods=["GET"])
def get_closest():
    global trainer
    
    if not trainer or not trainer.results:
        return jsonify({"error": "No results available"}), 404
    
    w1 = request.args.get("w1", type=float)
    w2 = request.args.get("w2", type=float)
    
    if w1 is None or w2 is None:
        return jsonify({"error": "Please provide w1 and w2 parameters"}), 400
    
    result = trainer.find_closest_result(w1, w2)
    
    if result:
        return jsonify(asdict(result))
    
    return jsonify({"error": "No matching result found"}), 404


@app.route("/api/calculate", methods=["GET"])
def calculate():
    from multi_objective.env import MultiObjectiveEnv
    
    x = request.args.get("x", type=float)
    
    if x is None:
        return jsonify({"error": "Please provide x parameter"}), 400
    
    x = max(0.0, min(1.0, x))
    f1 = MultiObjectiveEnv.compute_f1(x)
    f2 = MultiObjectiveEnv.compute_f2(x)
    
    return jsonify({
        "x": x,
        "f1": float(f1),
        "f2": float(f2),
    })


def generate_demo_data():
    """生成演示数据，避免等待训练"""
    global cached_results, trainer, training_status
    
    import numpy as np
    
    n_points = 20
    results = []
    
    for i in range(n_points):
        w1 = i / (n_points - 1)
        w2 = 1.0 - w1
        
        t = w1 * np.pi
        
        f1 = np.sin(3 * t / 2) + 0.5
        f2 = np.cos(3 * t / 2) + 0.5
        
        x = t / (np.pi * 1.5)
        reward = w1 * f1 + w2 * f2
        
        results.append({
            "w1": w1,
            "w2": w2,
            "x": x,
            "f1": float(f1),
            "f2": float(f2),
            "reward": float(reward),
            "is_pareto_optimal": True
        })
    
    trainer = MultiObjectiveTrainer()
    from multi_objective.trainer import TrainingResult
    trainer.results = [TrainingResult(**r) for r in results]
    trainer.pareto_front = trainer.results
    
    cached_results = {
        "results": results,
        "pareto_front": results,
        "algorithm": "Demo",
    }
    
    training_status = {
        "status": "completed",
        "progress": 100,
        "message": "Demo data loaded. You can start real training if needed."
    }


if __name__ == "__main__":
    generate_demo_data()
    print("=" * 60)
    print("Multi-Objective Optimization Visualization Tool")
    print("=" * 60)
    print(f"Server starting at: http://localhost:8080")
    print(f"Demo data is pre-loaded. You can view the Pareto front immediately.")
    print(f"To train with real RL algorithms, click 'Start Training' button.")
    print("=" * 60)
    app.run(debug=False, host="0.0.0.0", port=8080, threaded=True, use_reloader=False)
