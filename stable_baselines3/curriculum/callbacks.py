from typing import Any, Optional

import numpy as np

from stable_baselines3.common.callbacks import BaseCallback, EventCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv, sync_envs_normalization

from stable_baselines3.curriculum.curriculum_env_wrapper import CurriculumEnvWrapper
from stable_baselines3.curriculum.curriculum_manager import CurriculumManager
from stable_baselines3.curriculum.strategies import DifficultyLevel


class CurriculumCallback(BaseCallback):
    def __init__(
        self,
        curriculum_manager: CurriculumManager,
        env_wrapper: Optional[CurriculumEnvWrapper] = None,
        eval_freq: int = 10000,
        n_eval_episodes: int = 5,
        eval_env: Optional[VecEnv] = None,
        deterministic: bool = True,
        verbose: int = 0,
    ):
        super().__init__(verbose=verbose)
        self.curriculum_manager = curriculum_manager
        self.env_wrapper = env_wrapper
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.eval_env = eval_env
        self.deterministic = deterministic

        self._last_eval_timestep = 0
        self._episode_rewards_buffer: list[float] = []
        self._episode_successes_buffer: list[bool] = []
        self._current_episode_reward = 0.0

    def _init_callback(self) -> None:
        if self.eval_env is None:
            self.eval_env = self.training_env

        self.curriculum_manager.update_timesteps(self.num_timesteps)

        if self.env_wrapper is not None:
            self.env_wrapper.set_difficulty(self.curriculum_manager.current_difficulty)

    def _on_step(self) -> bool:
        self.curriculum_manager.update_timesteps(self.num_timesteps)

        rewards = self.locals.get("rewards", np.array([0.0]))
        dones = self.locals.get("dones", np.array([False]))
        infos = self.locals.get("infos", [{}])

        for i, done in enumerate(dones):
            if i < len(rewards):
                self._current_episode_reward += float(rewards[i])

            if done:
                success = None
                if i < len(infos):
                    info = infos[i]
                    if "is_success" in info:
                        success = bool(info["is_success"])
                    elif "episode" in info and "is_success" in info["episode"]:
                        success = bool(info["episode"]["is_success"])

                final_reward = self._current_episode_reward
                if i < len(infos):
                    info = infos[i]
                    if "episode" in info and "r" in info["episode"]:
                        final_reward = float(info["episode"]["r"])

                self.curriculum_manager.record_episode(final_reward, success)
                self._episode_rewards_buffer.append(final_reward)
                if success is not None:
                    self._episode_successes_buffer.append(success)

                self._current_episode_reward = 0.0

        if self.n_calls % self.eval_freq == 0:
            self._evaluate_and_update()

        return True

    def _evaluate_and_update(self) -> None:
        if self.eval_env is not None:
            if self.model.get_vec_normalize_env() is not None:
                try:
                    sync_envs_normalization(self.training_env, self.eval_env)
                except AttributeError:
                    pass

            is_success_buffer: list[bool] = []

            def _log_success_callback(locals_: dict[str, Any], globals_: dict[str, Any]) -> None:
                info = locals_["info"]
                if locals_["done"]:
                    maybe_is_success = info.get("is_success")
                    if maybe_is_success is not None:
                        is_success_buffer.append(maybe_is_success)

            episode_rewards, episode_lengths = evaluate_policy(
                self.model,
                self.eval_env,
                n_eval_episodes=self.n_eval_episodes,
                deterministic=self.deterministic,
                return_episode_rewards=True,
                callback=_log_success_callback,
            )

            for reward in episode_rewards:
                success = None
                if is_success_buffer and len(is_success_buffer) > 0:
                    idx = episode_rewards.index(reward)
                    if idx < len(is_success_buffer):
                        success = is_success_buffer[idx]
                self.curriculum_manager.record_episode(float(reward), success)

        updated, reason = self.curriculum_manager.evaluate_and_update()

        if updated:
            if self.verbose >= 1:
                print(f"[Curriculum] Stage transition: {reason}")

            if self.env_wrapper is not None:
                new_difficulty = self.curriculum_manager.current_difficulty
                self.env_wrapper.set_difficulty(new_difficulty)
                if self.verbose >= 1:
                    print(f"[Curriculum] Updated environment to level {new_difficulty.level}: {new_difficulty.name}")

            self._episode_rewards_buffer = []
            self._episode_successes_buffer = []

        self.curriculum_manager.save_latest()

        self._last_eval_timestep = self.num_timesteps

    def _on_training_end(self) -> None:
        self.curriculum_manager.data_recorder.mark_completed()
        save_path = self.curriculum_manager.save()

        if self.verbose >= 1:
            print(f"[Curriculum] Training completed. Saved curriculum data to: {save_path}")

            summary = self.curriculum_manager.data_recorder.get_summary()
            print(f"[Curriculum] Summary:")
            print(f"  - Total stages: {summary['total_stages']}")
            print(f"  - Total timesteps: {summary['total_timesteps']}")
            print(f"  - Total transitions: {summary['total_transitions']}")


class EvalCurriculumCallback(EventCallback):
    def __init__(
        self,
        curriculum_manager: CurriculumManager,
        eval_env: VecEnv,
        callback_on_new_best: Optional[BaseCallback] = None,
        callback_after_eval: Optional[BaseCallback] = None,
        n_eval_episodes: int = 5,
        eval_freq: int = 10000,
        log_path: Optional[str] = None,
        best_model_save_path: Optional[str] = None,
        deterministic: bool = True,
        render: bool = False,
        verbose: int = 1,
        warn: bool = True,
    ):
        super().__init__(callback_after_eval, verbose=verbose)

        self.curriculum_manager = curriculum_manager
        self.callback_on_new_best = callback_on_new_best
        if self.callback_on_new_best is not None:
            self.callback_on_new_best.parent = self

        self.n_eval_episodes = n_eval_episodes
        self.eval_freq = eval_freq
        self.best_mean_reward = -float("inf")
        self.last_mean_reward = -float("inf")
        self.deterministic = deterministic
        self.render = render
        self.warn = warn

        if not isinstance(eval_env, VecEnv):
            eval_env = DummyVecEnv([lambda: eval_env])

        self.eval_env = eval_env
        self.best_model_save_path = best_model_save_path
        if log_path is not None:
            import os
            log_path = os.path.join(log_path, "evaluations")
        self.log_path = log_path

    def _init_callback(self) -> None:
        if not isinstance(self.training_env, type(self.eval_env)):
            import warnings
            warnings.warn(
                "Training and eval env are not of the same type"
                f"{self.training_env} != {self.eval_env}"
            )

        import os
        if self.best_model_save_path is not None:
            os.makedirs(self.best_model_save_path, exist_ok=True)
        if self.log_path is not None:
            os.makedirs(os.path.dirname(self.log_path), exist_ok=True)

        if self.callback_on_new_best is not None:
            self.callback_on_new_best.init_callback(self.model)

        self.curriculum_manager.update_timesteps(self.num_timesteps)

    def _on_step(self) -> bool:
        continue_training = True

        self.curriculum_manager.update_timesteps(self.num_timesteps)

        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            if self.model.get_vec_normalize_env() is not None:
                try:
                    sync_envs_normalization(self.training_env, self.eval_env)
                except AttributeError as e:
                    raise AssertionError(
                        "Training and eval env are not wrapped the same way, "
                        "see https://stable-baselines3.readthedocs.io/en/master/guide/callbacks.html#evalcallback "
                        "and warning above."
                    ) from e

            episode_rewards, episode_lengths = evaluate_policy(
                self.model,
                self.eval_env,
                n_eval_episodes=self.n_eval_episodes,
                render=self.render,
                deterministic=self.deterministic,
                return_episode_rewards=True,
                warn=self.warn,
            )

            for reward in episode_rewards:
                self.curriculum_manager.record_episode(float(reward))

            mean_reward = float(np.mean(episode_rewards))
            std_reward = float(np.std(episode_rewards))
            self.last_mean_reward = mean_reward

            if self.verbose >= 1:
                print(f"Eval num_timesteps={self.num_timesteps}, "
                      f"episode_reward={mean_reward:.2f} +/- {std_reward:.2f}")

            updated, reason = self.curriculum_manager.evaluate_and_update()

            if updated:
                if self.verbose >= 1:
                    print(f"[Curriculum] Stage transition: {reason}")

            self.curriculum_manager.save_latest()

            if mean_reward > self.best_mean_reward:
                if self.verbose >= 1:
                    print("New best mean reward!")
                if self.best_model_save_path is not None:
                    import os
                    self.model.save(os.path.join(self.best_model_save_path, "best_model"))
                self.best_mean_reward = mean_reward
                if self.callback_on_new_best is not None:
                    continue_training = self.callback_on_new_best.on_step()

            if self.callback is not None:
                continue_training = continue_training and self._on_event()

        return continue_training

    def _on_training_end(self) -> None:
        self.curriculum_manager.data_recorder.mark_completed()
        save_path = self.curriculum_manager.save()

        if self.verbose >= 1:
            print(f"[Curriculum] Training completed. Saved to: {save_path}")

    def update_child_locals(self, locals_: dict[str, Any]) -> None:
        if self.callback:
            self.callback.update_locals(locals_)
