from typing import Any, Callable, Optional

from stable_baselines3.curriculum.data_recorder import DataRecorder, StageMetrics
from stable_baselines3.curriculum.strategies import (
    BaseCurriculumStrategy,
    DifficultyLevel,
)


class CurriculumManager:
    def __init__(
        self,
        difficulty_levels: list[DifficultyLevel],
        strategy: BaseCurriculumStrategy,
        experiment_name: str = "curriculum_experiment",
        log_dir: Optional[str] = None,
        on_stage_transition: Optional[Callable[[DifficultyLevel, DifficultyLevel, str], None]] = None,
    ):
        self.difficulty_levels = difficulty_levels
        self.strategy = strategy
        self.data_recorder = DataRecorder(
            experiment_name=experiment_name,
            difficulty_levels=difficulty_levels,
            log_dir=log_dir,
        )
        self.on_stage_transition = on_stage_transition

        self._current_stage = 0
        self._last_evaluation_metrics: Optional[StageMetrics] = None
        self._total_timesteps = 0
        self._stage_start_timesteps = 0

    @property
    def current_difficulty(self) -> DifficultyLevel:
        return self.strategy.current_level

    @property
    def current_stage(self) -> int:
        return self._current_stage

    @property
    def total_timesteps(self) -> int:
        return self._total_timesteps

    def record_episode(self, reward: float, success: Optional[bool] = None) -> None:
        self.data_recorder.record_episode(reward, success)

    def update_timesteps(self, timesteps: int) -> None:
        self._total_timesteps = timesteps

    def evaluate_and_update(
        self,
        force_update: bool = False,
    ) -> tuple[bool, Optional[str]]:
        current_stats = self.data_recorder.get_current_stage_stats()

        metrics = StageMetrics(
            stage=self._current_stage,
            difficulty_level=self.current_difficulty.level,
            total_timesteps=self._total_timesteps,
            mean_reward=current_stats["mean_reward"],
            std_reward=current_stats["std_reward"],
            success_rate=current_stats["success_rate"],
            episodes_count=current_stats["episodes_completed"],
            timestamp=__import__("time").time(),
        )

        self._last_evaluation_metrics = self.data_recorder.record_stage_metrics(
            stage=self._current_stage,
            difficulty_level=self.current_difficulty.level,
            total_timesteps=self._total_timesteps,
        )

        history = self.data_recorder.get_stage_metrics_history()

        should_update, reason = self.strategy.should_update_level(metrics, history)

        if should_update or force_update:
            target_level = self.strategy.get_target_level(metrics, history)

            if target_level != self.strategy.current_level_index:
                old_level = self.current_difficulty
                self.strategy.set_level(target_level)
                new_level = self.current_difficulty

                self.data_recorder.record_stage_transition(
                    from_level=old_level.level,
                    to_level=new_level.level,
                    total_timesteps=self._total_timesteps,
                    reason=reason,
                    metrics_before=metrics,
                )

                self._current_stage = target_level
                self._stage_start_timesteps = self._total_timesteps

                if self.on_stage_transition:
                    self.on_stage_transition(old_level, new_level, reason or "Manual update")

                return True, f"Transitioned from level {old_level.level} to {new_level.level}: {reason}"

        return False, reason

    def set_difficulty_manually(self, level_index: int) -> tuple[bool, str]:
        if 0 <= level_index < len(self.difficulty_levels):
            old_level = self.current_difficulty
            self.strategy.set_level(level_index)
            new_level = self.current_difficulty

            self.data_recorder.record_stage_transition(
                from_level=old_level.level,
                to_level=new_level.level,
                total_timesteps=self._total_timesteps,
                reason="Manual override",
                metrics_before=self._last_evaluation_metrics,
            )

            self._current_stage = level_index

            if self.on_stage_transition:
                self.on_stage_transition(old_level, new_level, "Manual override")

            return True, f"Manually set difficulty to level {level_index}"
        return False, f"Invalid level index: {level_index}"

    def get_status(self) -> dict[str, Any]:
        current_stats = self.data_recorder.get_current_stage_stats()
        history = self.data_recorder.get_stage_metrics_history()

        return {
            "experiment_name": self.data_recorder.experiment_name,
            "current_stage": self._current_stage,
            "current_difficulty": self.current_difficulty.to_dict(),
            "total_timesteps": self._total_timesteps,
            "current_stage_stats": current_stats,
            "num_evaluations": len(history),
            "num_transitions": len(self.data_recorder.record.stage_transitions),
            "strategy_type": self.strategy.__class__.__name__,
            "is_at_max_level": self.strategy.is_at_max_level,
        }

    def get_training_data(self) -> dict[str, Any]:
        history = self.data_recorder.get_stage_metrics_history()
        transitions = self.data_recorder.record.stage_transitions

        chart_data = []
        for metrics in history:
            chart_data.append({
                "timestep": metrics.total_timesteps,
                "stage": metrics.stage,
                "difficulty_level": metrics.difficulty_level,
                "mean_reward": metrics.mean_reward,
                "std_reward": metrics.std_reward,
                "success_rate": metrics.success_rate,
                "episodes": metrics.episodes_count,
                "timestamp": metrics.timestamp,
            })

        transition_markers = []
        for transition in transitions:
            transition_markers.append({
                "timestep": transition["total_timesteps"],
                "from_level": transition["from_level"],
                "to_level": transition["to_level"],
                "reason": transition.get("reason"),
                "timestamp": transition["timestamp"],
            })

        return {
            "experiment_name": self.data_recorder.experiment_name,
            "difficulty_levels": [l.to_dict() for l in self.difficulty_levels],
            "chart_data": chart_data,
            "transition_markers": transition_markers,
            "current_status": self.get_status(),
            "summary": self.data_recorder.get_summary(),
        }

    def save(self) -> str:
        return self.data_recorder.save()

    def save_latest(self) -> str:
        return self.data_recorder.save_latest()

    @classmethod
    def load(
        cls,
        filepath: str,
        strategy: BaseCurriculumStrategy,
        on_stage_transition: Optional[Callable[[DifficultyLevel, DifficultyLevel, str], None]] = None,
    ) -> "CurriculumManager":
        recorder = DataRecorder.load(filepath)

        difficulty_levels = [
            DifficultyLevel(
                level=l["level"],
                name=l["name"],
                config=l.get("config", {}),
                noise_scale=l.get("noise_scale", 0.0),
                constraint_level=l.get("constraint_level", 0.0),
            )
            for l in recorder.record.difficulty_levels
        ]

        manager = cls.__new__(cls)
        manager.difficulty_levels = difficulty_levels
        manager.strategy = strategy
        manager.data_recorder = recorder
        manager.on_stage_transition = on_stage_transition

        manager._current_stage = recorder.record.current_stage
        manager._total_timesteps = recorder.record.total_timesteps
        manager._stage_start_timesteps = recorder.record.total_timesteps
        manager._last_evaluation_metrics = None

        if recorder.get_stage_metrics_history():
            last_m = recorder.get_stage_metrics_history()[-1]
            manager._last_evaluation_metrics = last_m

        return manager

    def reset(self) -> None:
        self.strategy.reset()
        self._current_stage = 0
        self._total_timesteps = 0
        self._stage_start_timesteps = 0
        self._last_evaluation_metrics = None

        experiment_name = self.data_recorder.experiment_name
        log_dir = str(self.data_recorder.log_dir)

        self.data_recorder = DataRecorder(
            experiment_name=experiment_name,
            difficulty_levels=self.difficulty_levels,
            log_dir=log_dir,
        )
