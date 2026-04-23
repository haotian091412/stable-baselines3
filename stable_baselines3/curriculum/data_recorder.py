import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from stable_baselines3.curriculum.strategies import DifficultyLevel, StageMetrics


@dataclass
class StageTransition:
    from_level: int
    to_level: int
    timestamp: float
    total_timesteps: int
    reason: Optional[str] = None
    metrics_before: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "from_level": self.from_level,
            "to_level": self.to_level,
            "timestamp": self.timestamp,
            "total_timesteps": self.total_timesteps,
            "reason": self.reason,
            "metrics_before": self.metrics_before,
        }


@dataclass
class TrainingRecord:
    experiment_name: str
    start_time: float
    difficulty_levels: list[dict[str, Any]]
    stage_metrics: list[dict[str, Any]] = field(default_factory=list)
    stage_transitions: list[dict[str, Any]] = field(default_factory=list)
    current_stage: int = 0
    total_timesteps: int = 0
    end_time: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_name": self.experiment_name,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "difficulty_levels": self.difficulty_levels,
            "stage_metrics": self.stage_metrics,
            "stage_transitions": self.stage_transitions,
            "current_stage": self.current_stage,
            "total_timesteps": self.total_timesteps,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainingRecord":
        return cls(
            experiment_name=data["experiment_name"],
            start_time=data["start_time"],
            difficulty_levels=data["difficulty_levels"],
            stage_metrics=data.get("stage_metrics", []),
            stage_transitions=data.get("stage_transitions", []),
            current_stage=data.get("current_stage", 0),
            total_timesteps=data.get("total_timesteps", 0),
            end_time=data.get("end_time"),
        )


class DataRecorder:
    def __init__(
        self,
        experiment_name: str,
        difficulty_levels: list[DifficultyLevel],
        log_dir: Optional[str] = None,
    ):
        self.experiment_name = experiment_name
        self.log_dir = Path(log_dir) if log_dir else Path.cwd() / "curriculum_logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.record = TrainingRecord(
            experiment_name=experiment_name,
            start_time=time.time(),
            difficulty_levels=[l.to_dict() for l in difficulty_levels],
        )

        self._current_stage_episode_rewards: list[float] = []
        self._current_stage_successes: list[bool] = []
        self._current_stage_start_timesteps: int = 0

    def record_episode(self, reward: float, success: Optional[bool] = None) -> None:
        self._current_stage_episode_rewards.append(reward)
        if success is not None:
            self._current_stage_successes.append(success)

    def record_stage_metrics(
        self,
        stage: int,
        difficulty_level: int,
        total_timesteps: int,
    ) -> StageMetrics:
        rewards = self._current_stage_episode_rewards
        successes = self._current_stage_successes

        mean_reward = float(np.mean(rewards)) if rewards else 0.0
        std_reward = float(np.std(rewards)) if rewards else 0.0
        success_rate = float(np.mean(successes)) if successes else 0.0
        episodes_count = len(rewards)

        metrics = StageMetrics(
            stage=stage,
            difficulty_level=difficulty_level,
            total_timesteps=total_timesteps,
            mean_reward=mean_reward,
            std_reward=std_reward,
            success_rate=success_rate,
            episodes_count=episodes_count,
            timestamp=time.time(),
        )

        self.record.stage_metrics.append(metrics.to_dict())
        self.record.current_stage = stage
        self.record.total_timesteps = total_timesteps

        self._current_stage_episode_rewards = []
        self._current_stage_successes = []
        self._current_stage_start_timesteps = total_timesteps

        return metrics

    def record_stage_transition(
        self,
        from_level: int,
        to_level: int,
        total_timesteps: int,
        reason: Optional[str] = None,
        metrics_before: Optional[StageMetrics] = None,
    ) -> StageTransition:
        transition = StageTransition(
            from_level=from_level,
            to_level=to_level,
            timestamp=time.time(),
            total_timesteps=total_timesteps,
            reason=reason,
            metrics_before=metrics_before.to_dict() if metrics_before else None,
        )

        self.record.stage_transitions.append(transition.to_dict())
        return transition

    def get_stage_metrics_history(self) -> list[StageMetrics]:
        return [
            StageMetrics(
                stage=m["stage"],
                difficulty_level=m["difficulty_level"],
                total_timesteps=m["total_timesteps"],
                mean_reward=m["mean_reward"],
                std_reward=m["std_reward"],
                success_rate=m["success_rate"],
                episodes_count=m["episodes_count"],
                timestamp=m["timestamp"],
            )
            for m in self.record.stage_metrics
        ]

    def get_current_stage_stats(self) -> dict[str, Any]:
        rewards = self._current_stage_episode_rewards
        successes = self._current_stage_successes

        return {
            "episodes_completed": len(rewards),
            "mean_reward": float(np.mean(rewards)) if rewards else 0.0,
            "std_reward": float(np.std(rewards)) if rewards else 0.0,
            "success_rate": float(np.mean(successes)) if successes else 0.0,
            "current_stage": self.record.current_stage,
            "total_timesteps": self.record.total_timesteps,
        }

    def save(self) -> str:
        filepath = self.log_dir / f"{self.experiment_name}_{int(time.time())}.json"
        with open(filepath, "w") as f:
            json.dump(self.record.to_dict(), f, indent=2)
        return str(filepath)

    def save_latest(self) -> str:
        filepath = self.log_dir / f"{self.experiment_name}_latest.json"
        with open(filepath, "w") as f:
            json.dump(self.record.to_dict(), f, indent=2)
        return str(filepath)

    @classmethod
    def load(cls, filepath: str) -> "DataRecorder":
        with open(filepath, "r") as f:
            data = json.load(f)

        record = TrainingRecord.from_dict(data)

        recorder = cls.__new__(cls)
        recorder.experiment_name = record.experiment_name
        recorder.log_dir = Path(filepath).parent
        recorder.record = record
        recorder._current_stage_episode_rewards = []
        recorder._current_stage_successes = []
        recorder._current_stage_start_timesteps = record.total_timesteps

        return recorder

    def get_summary(self) -> dict[str, Any]:
        metrics = self.get_stage_metrics_history()
        transitions = self.record.stage_transitions

        if not metrics:
            return {
                "experiment_name": self.experiment_name,
                "total_stages": 0,
                "total_timesteps": 0,
                "total_transitions": 0,
                "status": "not_started",
            }

        rewards_by_stage: dict[int, list[float]] = {}
        success_rates_by_stage: dict[int, list[float]] = {}

        for m in metrics:
            if m.stage not in rewards_by_stage:
                rewards_by_stage[m.stage] = []
                success_rates_by_stage[m.stage] = []
            rewards_by_stage[m.stage].append(m.mean_reward)
            success_rates_by_stage[m.stage].append(m.success_rate)

        stage_summaries = []
        for stage in sorted(rewards_by_stage.keys()):
            stage_summaries.append({
                "stage": stage,
                "mean_reward": float(np.mean(rewards_by_stage[stage])),
                "std_reward": float(np.std(rewards_by_stage[stage])),
                "mean_success_rate": float(np.mean(success_rates_by_stage[stage])),
                "num_evaluations": len(rewards_by_stage[stage]),
            })

        return {
            "experiment_name": self.experiment_name,
            "start_time": self.record.start_time,
            "end_time": self.record.end_time,
            "total_stages": len(rewards_by_stage),
            "total_timesteps": self.record.total_timesteps,
            "total_transitions": len(transitions),
            "current_stage": self.record.current_stage,
            "stage_summaries": stage_summaries,
            "status": "completed" if self.record.end_time else "running",
        }

    def mark_completed(self) -> None:
        self.record.end_time = time.time()
