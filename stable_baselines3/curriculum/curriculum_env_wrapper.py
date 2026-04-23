from typing import Any, Optional, SupportsFloat, Union

import gymnasium as gym
import numpy as np

from stable_baselines3.curriculum.strategies import DifficultyLevel


class CurriculumEnvWrapper(gym.Wrapper):
    def __init__(
        self,
        env: gym.Env,
        initial_difficulty: DifficultyLevel,
        noise_mode: str = "observation",
        constraint_mode: str = "action_scale",
    ):
        super().__init__(env)
        self._current_difficulty = initial_difficulty
        self.noise_mode = noise_mode
        self.constraint_mode = constraint_mode
        self._episode_steps = 0
        self._validate_modes()

    def _validate_modes(self) -> None:
        valid_noise_modes = ["observation", "action", "both", "none"]
        if self.noise_mode not in valid_noise_modes:
            raise ValueError(f"noise_mode must be one of {valid_noise_modes}, got {self.noise_mode}")

        valid_constraint_modes = ["action_scale", "time_limit", "reward_penalty", "none"]
        if self.constraint_mode not in valid_constraint_modes:
            raise ValueError(f"constraint_mode must be one of {valid_constraint_modes}, got {self.constraint_mode}")

    @property
    def current_difficulty(self) -> DifficultyLevel:
        return self._current_difficulty

    def set_difficulty(self, difficulty: DifficultyLevel) -> None:
        self._current_difficulty = difficulty

    def _apply_noise(self, value: np.ndarray, noise_scale: float) -> np.ndarray:
        if noise_scale <= 0:
            return value
        noise = np.random.normal(0, noise_scale, size=value.shape)
        return value + noise

    def _apply_action_constraint(
        self, action: Union[int, np.ndarray, np.number]
    ) -> Union[int, np.ndarray, np.number]:
        constraint_level = self._current_difficulty.constraint_level

        if constraint_level <= 0 or self.constraint_mode == "none":
            return action

        if self.constraint_mode == "action_scale":
            if isinstance(action, (np.ndarray, np.number)):
                scale = 1.0 - constraint_level * 0.5
                return action * scale
            return action

        return action

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[dict[str, Any]] = None
    ) -> tuple[Any, dict[str, Any]]:
        observation, info = super().reset(seed=seed, options=options)
        self._episode_steps = 0

        if self.noise_mode in ["observation", "both"]:
            observation = self._apply_noise(
                np.asarray(observation),
                self._current_difficulty.noise_scale,
            )

        custom_config = self._current_difficulty.config
        if custom_config:
            info["difficulty_config"] = custom_config.copy()

        info["difficulty_level"] = self._current_difficulty.level
        info["difficulty_name"] = self._current_difficulty.name

        return observation, info

    def step(
        self, action: Union[np.ndarray, int, np.number]
    ) -> tuple[Any, SupportsFloat, bool, bool, dict[str, Any]]:
        constrained_action = self._apply_action_constraint(action)

        observation, reward, terminated, truncated, info = super().step(constrained_action)
        self._episode_steps += 1

        if self.noise_mode in ["observation", "both"]:
            observation = self._apply_noise(
                np.asarray(observation),
                self._current_difficulty.noise_scale,
            )

        reward = self._apply_reward_constraint(reward, info)

        info["difficulty_level"] = self._current_difficulty.level
        info["noise_scale"] = self._current_difficulty.noise_scale
        info["constraint_level"] = self._current_difficulty.constraint_level

        return observation, reward, terminated, truncated, info

    def _apply_reward_constraint(
        self, reward: SupportsFloat, info: dict[str, Any]
    ) -> SupportsFloat:
        constraint_level = self._current_difficulty.constraint_level

        if constraint_level <= 0 or self.constraint_mode not in ["reward_penalty", "time_limit"]:
            return reward

        if self.constraint_mode == "time_limit":
            max_steps = self._current_difficulty.config.get("max_steps", 1000)
            base_max_steps = self._current_difficulty.config.get("base_max_steps", 1000)
            effective_max = int(base_max_steps * (1 - constraint_level * 0.5))

            if self._episode_steps >= effective_max:
                return reward * 0.5

        elif self.constraint_mode == "reward_penalty":
            reward_multiplier = 1.0 - constraint_level * 0.3
            return reward * reward_multiplier

        return reward

    def get_difficulty_info(self) -> dict[str, Any]:
        return {
            "level": self._current_difficulty.level,
            "name": self._current_difficulty.name,
            "noise_scale": self._current_difficulty.noise_scale,
            "constraint_level": self._current_difficulty.constraint_level,
            "config": self._current_difficulty.config.copy(),
        }


class VecCurriculumWrapper:
    def __init__(
        self,
        venv,
        initial_difficulty: DifficultyLevel,
        noise_mode: str = "observation",
        constraint_mode: str = "action_scale",
    ):
        self.venv = venv
        self._current_difficulty = initial_difficulty
        self.noise_mode = noise_mode
        self.constraint_mode = constraint_mode
        self.num_envs = venv.num_envs
        self._episode_steps = np.zeros(self.num_envs, dtype=int)

    @property
    def current_difficulty(self) -> DifficultyLevel:
        return self._current_difficulty

    def set_difficulty(self, difficulty: DifficultyLevel) -> None:
        self._current_difficulty = difficulty

    def _apply_noise(self, value: np.ndarray, noise_scale: float) -> np.ndarray:
        if noise_scale <= 0:
            return value
        noise = np.random.normal(0, noise_scale, size=value.shape)
        return value + noise

    def reset(self):
        observations = self.venv.reset()
        self._episode_steps = np.zeros(self.num_envs, dtype=int)

        if self.noise_mode in ["observation", "both"]:
            observations = self._apply_noise(
                np.asarray(observations),
                self._current_difficulty.noise_scale,
            )

        return observations

    def step(self, actions):
        observations, rewards, dones, infos = self.venv.step(actions)

        self._episode_steps += 1

        reset_indices = np.where(dones)[0]
        if len(reset_indices) > 0:
            self._episode_steps[reset_indices] = 0

        if self.noise_mode in ["observation", "both"]:
            observations = self._apply_noise(
                np.asarray(observations),
                self._current_difficulty.noise_scale,
            )

        for i, info in enumerate(infos):
            info["difficulty_level"] = self._current_difficulty.level
            info["noise_scale"] = self._current_difficulty.noise_scale
            info["constraint_level"] = self._current_difficulty.constraint_level

        return observations, rewards, dones, infos

    def __getattr__(self, name):
        return getattr(self.venv, name)
