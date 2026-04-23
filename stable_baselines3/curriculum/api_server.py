import json
import os
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

from flask import Flask, jsonify, request
from flask_cors import CORS

from stable_baselines3.curriculum.curriculum_manager import CurriculumManager
from stable_baselines3.curriculum.data_recorder import DataRecorder
from stable_baselines3.curriculum.strategies import (
    DifficultyLevel,
    PerformanceBasedStrategy,
)


class CurriculumAPIServer:
    def __init__(
        self,
        curriculum_manager: Optional[CurriculumManager] = None,
        log_dir: Optional[str] = None,
        port: int = 5000,
        host: str = "0.0.0.0",
    ):
        self.curriculum_manager = curriculum_manager
        self.log_dir = Path(log_dir) if log_dir else Path.cwd() / "curriculum_logs"
        self.port = port
        self.host = host
        self.app = Flask(__name__)
        CORS(self.app)

        self._setup_routes()
        self._thread: Optional[threading.Thread] = None
        self._running = False

    def _setup_routes(self) -> None:
        @self.app.route("/api/status", methods=["GET"])
        def get_status():
            if self.curriculum_manager is None:
                return jsonify({"error": "Curriculum manager not initialized"}), 404
            return jsonify(self.curriculum_manager.get_status())

        @self.app.route("/api/training-data", methods=["GET"])
        def get_training_data():
            if self.curriculum_manager is None:
                return jsonify({"error": "Curriculum manager not initialized"}), 404
            return jsonify(self.curriculum_manager.get_training_data())

        @self.app.route("/api/difficulty-levels", methods=["GET"])
        def get_difficulty_levels():
            if self.curriculum_manager is None:
                return jsonify({"error": "Curriculum manager not initialized"}), 404
            levels = [l.to_dict() for l in self.curriculum_manager.difficulty_levels]
            return jsonify({"levels": levels})

        @self.app.route("/api/set-difficulty/<int:level_index>", methods=["POST"])
        def set_difficulty(level_index: int):
            if self.curriculum_manager is None:
                return jsonify({"error": "Curriculum manager not initialized"}), 404

            success, message = self.curriculum_manager.set_difficulty_manually(level_index)
            if success:
                return jsonify({"success": True, "message": message})
            return jsonify({"success": False, "message": message}), 400

        @self.app.route("/api/evaluate", methods=["POST"])
        def evaluate():
            if self.curriculum_manager is None:
                return jsonify({"error": "Curriculum manager not initialized"}), 404

            updated, reason = self.curriculum_manager.evaluate_and_update(force_update=True)
            return jsonify({
                "updated": updated,
                "reason": reason,
                "current_stage": self.curriculum_manager.current_stage,
                "current_difficulty": self.curriculum_manager.current_difficulty.to_dict(),
            })

        @self.app.route("/api/experiments", methods=["GET"])
        def list_experiments():
            if not self.log_dir.exists():
                return jsonify({"experiments": []})

            experiments = []
            for f in self.log_dir.glob("*.json"):
                try:
                    with open(f, "r") as fp:
                        data = json.load(fp)
                    experiments.append({
                        "filename": f.name,
                        "experiment_name": data.get("experiment_name"),
                        "start_time": data.get("start_time"),
                        "end_time": data.get("end_time"),
                        "total_timesteps": data.get("total_timesteps"),
                        "status": "completed" if data.get("end_time") else "running",
                    })
                except Exception:
                    continue

            return jsonify({"experiments": experiments})

        @self.app.route("/api/experiment/<filename>", methods=["GET"])
        def get_experiment(filename: str):
            filepath = self.log_dir / filename
            if not filepath.exists():
                return jsonify({"error": "Experiment not found"}), 404

            try:
                recorder = DataRecorder.load(str(filepath))
                return jsonify({
                    "summary": recorder.get_summary(),
                    "stage_metrics": recorder.record.stage_metrics,
                    "stage_transitions": recorder.record.stage_transitions,
                    "difficulty_levels": recorder.record.difficulty_levels,
                })
            except Exception as e:
                return jsonify({"error": str(e)}), 500

        @self.app.route("/api/chart-data", methods=["GET"])
        def get_chart_data():
            if self.curriculum_manager is None:
                latest_file = self.log_dir / "curriculum_experiment_latest.json"
                if latest_file.exists():
                    try:
                        recorder = DataRecorder.load(str(latest_file))
                        return jsonify(self._convert_to_chart_data(recorder))
                    except Exception:
                        pass
                return jsonify({"error": "Curriculum manager not initialized"}), 404

            return jsonify(self._convert_manager_to_chart_data())

        @self.app.route("/api/health", methods=["GET"])
        def health_check():
            return jsonify({
                "status": "healthy",
                "timestamp": time.time(),
                "manager_initialized": self.curriculum_manager is not None,
            })

    def _convert_to_chart_data(self, recorder: DataRecorder) -> dict[str, Any]:
        metrics = recorder.get_stage_metrics_history()
        transitions = recorder.record.stage_transitions

        chart_data = []
        for m in metrics:
            chart_data.append({
                "timestep": m.total_timesteps,
                "stage": m.stage,
                "difficulty_level": m.difficulty_level,
                "mean_reward": m.mean_reward,
                "std_reward": m.std_reward,
                "success_rate": m.success_rate,
                "episodes": m.episodes_count,
                "timestamp": m.timestamp,
            })

        transition_markers = []
        for t in transitions:
            transition_markers.append({
                "timestep": t["total_timesteps"],
                "from_level": t["from_level"],
                "to_level": t["to_level"],
                "reason": t.get("reason"),
                "timestamp": t["timestamp"],
            })

        return {
            "chart_data": chart_data,
            "transition_markers": transition_markers,
            "difficulty_levels": recorder.record.difficulty_levels,
            "summary": recorder.get_summary(),
        }

    def _convert_manager_to_chart_data(self) -> dict[str, Any]:
        if self.curriculum_manager is None:
            return {"chart_data": [], "transition_markers": [], "difficulty_levels": [], "summary": {}}

        data = self.curriculum_manager.get_training_data()
        return {
            "chart_data": data["chart_data"],
            "transition_markers": data["transition_markers"],
            "difficulty_levels": data["difficulty_levels"],
            "summary": data["summary"],
        }

    def set_manager(self, manager: CurriculumManager) -> None:
        self.curriculum_manager = manager

    def start(self, threaded: bool = False) -> None:
        if threaded:
            self._thread = threading.Thread(target=self._run_server, daemon=True)
            self._running = True
            self._thread.start()
        else:
            self._run_server()

    def _run_server(self) -> None:
        self.app.run(
            host=self.host,
            port=self.port,
            debug=False,
            use_reloader=False,
            threaded=True,
        )

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=5.0)


def create_default_api_server(
    log_dir: Optional[str] = None,
    port: int = 5000,
) -> CurriculumAPIServer:
    default_levels = [
        DifficultyLevel(level=0, name="Easy", noise_scale=0.0, constraint_level=0.0),
        DifficultyLevel(level=1, name="Medium", noise_scale=0.1, constraint_level=0.2),
        DifficultyLevel(level=2, name="Hard", noise_scale=0.2, constraint_level=0.4),
        DifficultyLevel(level=3, name="Expert", noise_scale=0.3, constraint_level=0.6),
    ]

    strategy = PerformanceBasedStrategy(
        difficulty_levels=default_levels,
        reward_threshold=0.8,
        success_rate_threshold=0.7,
        min_episodes=5,
    )

    manager = CurriculumManager(
        difficulty_levels=default_levels,
        strategy=strategy,
        experiment_name="default_experiment",
        log_dir=log_dir,
    )

    return CurriculumAPIServer(
        curriculum_manager=manager,
        log_dir=log_dir,
        port=port,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Curriculum RL API Server")
    parser.add_argument("--port", type=int, default=5000, help="Server port")
    parser.add_argument("--log-dir", type=str, default=None, help="Log directory")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Server host")

    args = parser.parse_args()

    server = create_default_api_server(
        log_dir=args.log_dir,
        port=args.port,
    )

    print(f"Starting Curriculum RL API Server on http://{args.host}:{args.port}")
    print(f"Available endpoints:")
    print(f"  GET  /api/health          - Health check")
    print(f"  GET  /api/status          - Current training status")
    print(f"  GET  /api/training-data   - Full training data")
    print(f"  GET  /api/chart-data      - Chart-ready data")
    print(f"  GET  /api/difficulty-levels - List all difficulty levels")
    print(f"  POST /api/set-difficulty/<index> - Manually set difficulty level")
    print(f"  POST /api/evaluate        - Trigger evaluation and update")
    print(f"  GET  /api/experiments     - List all saved experiments")
    print(f"  GET  /api/experiment/<filename> - Get specific experiment data")

    server.start()
