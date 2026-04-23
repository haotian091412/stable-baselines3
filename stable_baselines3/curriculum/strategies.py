from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np


@dataclass
class DifficultyLevel:
    level: int
    name: str
    config: dict[str, Any] = field(default_factory=dict)
    noise_scale: float = 0.0
    constraint_level: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "name": self.name,
            "config": self.config,
            "noise_scale": self.noise_scale,
            "constraint_level": self.constraint_level,
        }


@dataclass
class StageMetrics:
    stage: int
    difficulty_level: int
    total_timesteps: int
    mean_reward: float
    std_reward: float
    success_rate: float
    episodes_count: int
    timestamp: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "difficulty_level": self.difficulty_level,
            "total_timesteps": self.total_timesteps,
            "mean_reward": self.mean_reward,
            "std_reward": self.std_reward,
            "success_rate": self.success_rate,
            "episodes_count": self.episodes_count,
            "timestamp": self.timestamp,
        }


class BaseCurriculumStrategy(ABC):
    def __init__(self, difficulty_levels: list[DifficultyLevel]):
        self.difficulty_levels = difficulty_levels
        self.current_level_index = 0
        self._validate_levels()

    def _validate_levels(self) -> None:
        if not self.difficulty_levels:
            raise ValueError("Difficulty levels cannot be empty")
        levels = [l.level for l in self.difficulty_levels]
        if len(levels) != len(set(levels)):
            raise ValueError("Difficulty levels must have unique level numbers")

    @property
    def current_level(self) -> DifficultyLevel:
        return self.difficulty_levels[self.current_level_index]

    @property
    def max_level(self) -> int:
        return len(self.difficulty_levels) - 1

    @property
    def is_at_max_level(self) -> bool:
        return self.current_level_index >= self.max_level

    def can_increase(self) -> bool:
        return self.current_level_index < self.max_level

    def can_decrease(self) -> bool:
        return self.current_level_index > 0

    def increase_level(self) -> bool:
        if self.can_increase():
            self.current_level_index += 1
            return True
        return False

    def decrease_level(self) -> bool:
        if self.can_decrease():
            self.current_level_index -= 1
            return True
        return False

    def set_level(self, level_index: int) -> bool:
        if 0 <= level_index <= self.max_level:
            self.current_level_index = level_index
            return True
        return False

    @abstractmethod
    def should_update_level(
        self,
        current_metrics: StageMetrics,
        history: list[StageMetrics],
    ) -> tuple[bool, Optional[str]]:
        pass

    @abstractmethod
    def get_target_level(
        self,
        current_metrics: StageMetrics,
        history: list[StageMetrics],
    ) -> int:
        pass

    def reset(self) -> None:
        self.current_level_index = 0


class PerformanceBasedStrategy(BaseCurriculumStrategy):
    def __init__(
        self,
        difficulty_levels: list[DifficultyLevel],
        reward_threshold: float = 0.8,
        success_rate_threshold: float = 0.7,
        min_episodes: int = 10,
        window_size: int = 5,
    ):
        super().__init__(difficulty_levels)
        self.reward_threshold = reward_threshold
        self.success_rate_threshold = success_rate_threshold
        self.min_episodes = min_episodes
        self.window_size = window_size

    def _get_recent_metrics(self, history: list[StageMetrics]) -> list[StageMetrics]:
        if not history:
            return []
        current_stage = history[-1].stage
        recent = [m for m in history if m.stage == current_stage]
        return recent[-self.window_size :] if self.window_size > 0 else recent

    def _calculate_average_metrics(
        self, metrics_list: list[StageMetrics]
    ) -> tuple[float, float]:
        if not metrics_list:
            return 0.0, 0.0
        total_episodes = sum(m.episodes_count for m in metrics_list)
        if total_episodes == 0:
            return 0.0, 0.0
        weighted_reward = sum(m.mean_reward * m.episodes_count for m in metrics_list) / total_episodes
        weighted_success = sum(m.success_rate * m.episodes_count for m in metrics_list) / total_episodes
        return weighted_reward, weighted_success

    def should_update_level(
        self,
        current_metrics: StageMetrics,
        history: list[StageMetrics],
    ) -> tuple[bool, Optional[str]]:
        if current_metrics.episodes_count < self.min_episodes:
            return False, f"Need at least {self.min_episodes} episodes, have {current_metrics.episodes_count}"

        recent_metrics = self._get_recent_metrics(history)
        if not recent_metrics:
            recent_metrics = [current_metrics]

        avg_reward, avg_success = self._calculate_average_metrics(recent_metrics)

        if self.can_increase() and avg_success >= self.success_rate_threshold:
            return True, f"Success rate {avg_success:.2%} >= threshold {self.success_rate_threshold:.2%}"

        if self.can_decrease() and avg_success < self.success_rate_threshold * 0.5:
            return True, f"Success rate {avg_success:.2%} < {self.success_rate_threshold * 0.5:.2%}"

        return False, None

    def get_target_level(
        self,
        current_metrics: StageMetrics,
        history: list[StageMetrics],
    ) -> int:
        recent_metrics = self._get_recent_metrics(history)
        if not recent_metrics:
            recent_metrics = [current_metrics]

        avg_reward, avg_success = self._calculate_average_metrics(recent_metrics)

        if avg_success >= self.success_rate_threshold and self.can_increase():
            return self.current_level_index + 1

        if avg_success < self.success_rate_threshold * 0.5 and self.can_decrease():
            return self.current_level_index - 1

        return self.current_level_index


class StepBasedStrategy(BaseCurriculumStrategy):
    def __init__(
        self,
        difficulty_levels: list[DifficultyLevel],
        steps_per_level: int = 10000,
    ):
        super().__init__(difficulty_levels)
        self.steps_per_level = steps_per_level

    def should_update_level(
        self,
        current_metrics: StageMetrics,
        history: list[StageMetrics],
    ) -> tuple[bool, Optional[str]]:
        if not history:
            return False, "No history available"

        if self.is_at_max_level:
            return False, "Already at maximum level"

        current_stage_metrics = [m for m in history if m.stage == self.current_level_index]
        if not current_stage_metrics:
            return False, "No metrics for current stage"

        total_steps_in_stage = current_metrics.total_timesteps - current_stage_metrics[0].total_timesteps

        if total_steps_in_stage >= self.steps_per_level:
            return True, f"Completed {total_steps_in_stage} steps in current stage (>= {self.steps_per_level})"

        return False, f"Only {total_steps_in_stage} steps in current stage (< {self.steps_per_level})"

    def get_target_level(
        self,
        current_metrics: StageMetrics,
        history: list[StageMetrics],
    ) -> int:
        if self.can_increase():
            return self.current_level_index + 1
        return self.current_level_index


class ThresholdBasedStrategy(BaseCurriculumStrategy):
    def __init__(
        self,
        difficulty_levels: list[DifficultyLevel],
        thresholds: dict[int, dict[str, float]],
        min_episodes: int = 5,
    ):
        super().__init__(difficulty_levels)
        self.thresholds = thresholds
        self.min_episodes = min_episodes
        self._validate_thresholds()

    def _validate_thresholds(self) -> None:
        for level in range(len(self.difficulty_levels)):
            if level not in self.thresholds:
                self.thresholds[level] = {
                    "increase_reward": float("inf"),
                    "increase_success": 1.0,
                    "decrease_reward": -float("inf"),
                    "decrease_success": 0.0,
                }

    def should_update_level(
        self,
        current_metrics: StageMetrics,
        history: list[StageMetrics],
    ) -> tuple[bool, Optional[str]]:
        if current_metrics.episodes_count < self.min_episodes:
            return False, None

        current_thresholds = self.thresholds.get(self.current_level_index, {})

        if self.can_increase():
            increase_reward = current_thresholds.get("increase_reward", float("inf"))
            increase_success = current_thresholds.get("increase_success", 1.0)

            if current_metrics.mean_reward >= increase_reward and current_metrics.success_rate >= increase_success:
                return True, f"Met increase thresholds: reward={current_metrics.mean_reward:.2f}, success={current_metrics.success_rate:.2%}"

        if self.can_decrease():
            decrease_reward = current_thresholds.get("decrease_reward", -float("inf"))
            decrease_success = current_thresholds.get("decrease_success", 0.0)

            if current_metrics.mean_reward <= decrease_reward or current_metrics.success_rate <= decrease_success:
                return True, f"Met decrease thresholds: reward={current_metrics.mean_reward:.2f}, success={current_metrics.success_rate:.2%}"

        return False, None

    def get_target_level(
        self,
        current_metrics: StageMetrics,
        history: list[StageMetrics],
    ) -> int:
        current_thresholds = self.thresholds.get(self.current_level_index, {})

        if self.can_increase():
            increase_reward = current_thresholds.get("increase_reward", float("inf"))
            increase_success = current_thresholds.get("increase_success", 1.0)

            if current_metrics.mean_reward >= increase_reward and current_metrics.success_rate >= increase_success:
                return self.current_level_index + 1

        if self.can_decrease():
            decrease_reward = current_thresholds.get("decrease_reward", -float("inf"))
            decrease_success = current_thresholds.get("decrease_success", 0.0)

            if current_metrics.mean_reward <= decrease_reward or current_metrics.success_rate <= decrease_success:
                return self.current_level_index - 1

        return self.current_level_index


class CombinedStrategy(BaseCurriculumStrategy):
    def __init__(
        self,
        difficulty_levels: list[DifficultyLevel],
        strategies: list[BaseCurriculumStrategy],
        combination_mode: str = "any",
    ):
        super().__init__(difficulty_levels)
        self.strategies = strategies
        self.combination_mode = combination_mode

    def should_update_level(
        self,
        current_metrics: StageMetrics,
        history: list[StageMetrics],
    ) -> tuple[bool, Optional[str]]:
        results = [s.should_update_level(current_metrics, history) for s in self.strategies]
        reasons = [r[1] for r in results if r[0] and r[1] is not None]

        if self.combination_mode == "any":
            should_update = any(r[0] for r in results)
            reason = " | ".join(reasons) if reasons else None
            return should_update, reason

        elif self.combination_mode == "all":
            should_update = all(r[0] for r in results)
            reason = " & ".join(reasons) if reasons and should_update else None
            return should_update, reason

        return False, None

    def get_target_level(
        self,
        current_metrics: StageMetrics,
        history: list[StageMetrics],
    ) -> int:
        target_levels = [s.get_target_level(current_metrics, history) for s in self.strategies]

        if self.combination_mode == "any":
            return max(target_levels)
        elif self.combination_mode == "all":
            return min(target_levels)

        return self.current_level_index

    def reset(self) -> None:
        super().reset()
        for strategy in self.strategies:
            strategy.reset()
