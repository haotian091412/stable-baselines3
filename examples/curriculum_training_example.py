"""
Curriculum RL 课程学习系统示例脚本

此脚本演示如何使用课程学习系统来训练强化学习智能体，
包括动态调整环境难度、记录训练指标、可视化训练过程。

运行方式:
    python examples/curriculum_training_example.py
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Optional

import gymnasium as gym
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecMonitor

from stable_baselines3.curriculum import (
    CurriculumManager,
    CurriculumEnvWrapper,
    CurriculumCallback,
    CurriculumAPIServer,
    DifficultyLevel,
    PerformanceBasedStrategy,
    StepBasedStrategy,
    CombinedStrategy,
    ThresholdBasedStrategy,
)


def create_difficulty_levels() -> list[DifficultyLevel]:
    """创建难度级别配置"""
    return [
        DifficultyLevel(
            level=0,
            name="Easy",
            noise_scale=0.0,
            constraint_level=0.0,
            config={"max_steps": 500, "goal_tolerance": 0.1},
        ),
        DifficultyLevel(
            level=1,
            name="Medium",
            noise_scale=0.1,
            constraint_level=0.2,
            config={"max_steps": 400, "goal_tolerance": 0.08},
        ),
        DifficultyLevel(
            level=2,
            name="Hard",
            noise_scale=0.2,
            constraint_level=0.4,
            config={"max_steps": 300, "goal_tolerance": 0.05},
        ),
        DifficultyLevel(
            level=3,
            name="Expert",
            noise_scale=0.3,
            constraint_level=0.6,
            config={"max_steps": 200, "goal_tolerance": 0.03},
        ),
    ]


def create_curriculum_strategy(
    strategy_type: str,
    difficulty_levels: list[DifficultyLevel],
) -> Any:
    """创建课程学习策略"""
    if strategy_type == "performance":
        return PerformanceBasedStrategy(
            difficulty_levels=difficulty_levels,
            reward_threshold=0.8,
            success_rate_threshold=0.7,
            min_episodes=10,
            window_size=5,
        )
    elif strategy_type == "step":
        return StepBasedStrategy(
            difficulty_levels=difficulty_levels,
            steps_per_level=20000,
        )
    elif strategy_type == "threshold":
        thresholds = {
            0: {
                "increase_reward": 200.0,
                "increase_success": 0.7,
                "decrease_reward": 50.0,
                "decrease_success": 0.3,
            },
            1: {
                "increase_reward": 180.0,
                "increase_success": 0.75,
                "decrease_reward": 80.0,
                "decrease_success": 0.4,
            },
            2: {
                "increase_reward": 150.0,
                "increase_success": 0.8,
                "decrease_reward": 100.0,
                "decrease_success": 0.5,
            },
        }
        return ThresholdBasedStrategy(
            difficulty_levels=difficulty_levels,
            thresholds=thresholds,
            min_episodes=5,
        )
    elif strategy_type == "combined":
        perf_strategy = PerformanceBasedStrategy(
            difficulty_levels=difficulty_levels,
            reward_threshold=0.8,
            success_rate_threshold=0.7,
            min_episodes=10,
        )
        step_strategy = StepBasedStrategy(
            difficulty_levels=difficulty_levels,
            steps_per_level=50000,
        )
        return CombinedStrategy(
            difficulty_levels=difficulty_levels,
            strategies=[perf_strategy, step_strategy],
            combination_mode="any",
        )
    else:
        raise ValueError(f"Unknown strategy type: {strategy_type}")


class CustomCurriculumEnv(gym.Wrapper):
    """自定义课程学习环境包装器
    
    演示如何根据难度级别动态调整环境参数
    """

    def __init__(
        self,
        env: gym.Env,
        difficulty_level: DifficultyLevel,
    ):
        super().__init__(env)
        self._difficulty_level = difficulty_level
        self._current_step = 0

    def set_difficulty(self, level: DifficultyLevel) -> None:
        self._difficulty_level = level

    def reset(self, **kwargs):
        self._current_step = 0
        observation, info = super().reset(**kwargs)

        if self._difficulty_level.noise_scale > 0:
            noise = np.random.normal(
                0,
                self._difficulty_level.noise_scale,
                size=observation.shape,
            )
            observation = observation + noise

        info["difficulty_level"] = self._difficulty_level.level
        info["difficulty_name"] = self._difficulty_level.name
        return observation, info

    def step(self, action):
        self._current_step += 1

        if self._difficulty_level.constraint_level > 0:
            action_scale = 1.0 - self._difficulty_level.constraint_level * 0.3
            if isinstance(action, np.ndarray):
                action = action * action_scale

        observation, reward, terminated, truncated, info = super().step(action)

        if self._difficulty_level.noise_scale > 0:
            noise = np.random.normal(
                0,
                self._difficulty_level.noise_scale,
                size=observation.shape,
            )
            observation = observation + noise

        max_steps = self._difficulty_level.config.get("max_steps", 500)
        if self._current_step >= max_steps:
            truncated = True

        info["difficulty_level"] = self._difficulty_level.level
        info["noise_scale"] = self._difficulty_level.noise_scale
        info["constraint_level"] = self._difficulty_level.constraint_level
        info["step_count"] = self._current_step

        return observation, reward, terminated, truncated, info


def run_training(args):
    """运行课程学习训练"""
    print("=" * 60)
    print("Curriculum RL 课程学习训练示例")
    print("=" * 60)

    log_dir = Path(args.log_dir) / "curriculum_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[配置] 日志目录: {log_dir}")
    print(f"[配置] 策略类型: {args.strategy}")
    print(f"[配置] 环境: {args.env}")
    print(f"[配置] 总训练步数: {args.total_timesteps}")
    print(f"[配置] API 服务器: {'启用' if args.api_server else '禁用'}")
    print(f"[配置] API 端口: {args.api_port}")

    difficulty_levels = create_difficulty_levels()
    print(f"\n[配置] 定义了 {len(difficulty_levels)} 个难度级别:")
    for level in difficulty_levels:
        print(f"  - Level {level.level}: {level.name} "
              f"(noise={level.noise_scale:.2f}, constraint={level.constraint_level:.2f})")

    strategy = create_curriculum_strategy(args.strategy, difficulty_levels)
    print(f"\n[配置] 使用策略: {strategy.__class__.__name__}")

    curriculum_manager = CurriculumManager(
        difficulty_levels=difficulty_levels,
        strategy=strategy,
        experiment_name=f"curriculum_{args.env}_{args.strategy}",
        log_dir=str(log_dir),
    )

    api_server: Optional[CurriculumAPIServer] = None
    if args.api_server:
        print(f"\n[API] 启动 API 服务器 (端口: {args.api_port})...")
        api_server = CurriculumAPIServer(
            curriculum_manager=curriculum_manager,
            log_dir=str(log_dir),
            port=args.api_port,
        )
        api_server.start(threaded=True)
        print(f"[API] API 服务器已启动: http://localhost:{args.api_port}")
        print(f"[API] 可用端点:")
        print(f"      GET  /api/health          - 健康检查")
        print(f"      GET  /api/status          - 当前状态")
        print(f"      GET  /api/chart-data      - 图表数据")
        print(f"      POST /api/evaluate        - 执行评估")

    print("\n[环境] 创建环境...")

    def make_env():
        env = gym.make(args.env)
        env = CustomCurriculumEnv(env, difficulty_levels[0])
        return env

    env = make_vec_env(make_env, n_envs=args.n_envs)
    env = VecMonitor(env)

    print(f"[环境] 创建了 {args.n_envs} 个并行环境")

    def on_stage_transition(
        old_level: DifficultyLevel,
        new_level: DifficultyLevel,
        reason: str,
    ):
        """阶段转换回调"""
        print(f"\n[课程] {'='*50}")
        print(f"[课程] 阶段转换!")
        print(f"[课程]   从: Level {old_level.level} - {old_level.name}")
        print(f"[课程]   到: Level {new_level.level} - {new_level.name}")
        print(f"[课程]   原因: {reason}")
        print(f"[课程] {'='*50}\n")

        for venv in env.envs:
            if hasattr(venv, 'env') and hasattr(venv.env, 'set_difficulty'):
                venv.env.set_difficulty(new_level)

    curriculum_manager.on_stage_transition = on_stage_transition

    curriculum_callback = CurriculumCallback(
        curriculum_manager=curriculum_manager,
        eval_freq=args.eval_freq,
        n_eval_episodes=args.n_eval_episodes,
        verbose=1,
    )

    print("\n[模型] 创建 PPO 模型...")
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        verbose=1,
        tensorboard_log=str(log_dir / "tensorboard"),
    )

    print(f"\n[训练] 开始训练 (总步数: {args.total_timesteps})...")
    print("=" * 60)

    try:
        model.learn(
            total_timesteps=args.total_timesteps,
            callback=curriculum_callback,
            tb_log_name=f"curriculum_{args.env}",
            progress_bar=True,
        )
        print("\n[训练] 训练完成!")
    except KeyboardInterrupt:
        print("\n[训练] 训练被用户中断")

    summary = curriculum_manager.data_recorder.get_summary()
    print(f"\n[总结] 训练总结:")
    print(f"  - 实验名称: {summary['experiment_name']}")
    print(f"  - 总阶段数: {summary['total_stages']}")
    print(f"  - 总步数: {summary['total_timesteps']}")
    print(f"  - 阶段转换次数: {summary['total_transitions']}")
    print(f"  - 状态: {summary['status']}")

    if summary.get('stage_summaries'):
        print(f"\n[总结] 各阶段性能:")
        for stage_summary in summary['stage_summaries']:
            level = difficulty_levels[stage_summary['stage']]
            print(f"  Stage {stage_summary['stage']} ({level.name}):")
            print(f"    平均奖励: {stage_summary['mean_reward']:.2f} ± {stage_summary['std_reward']:.2f}")
            print(f"    平均成功率: {stage_summary['mean_success_rate']:.2%}")
            print(f"    评估次数: {stage_summary['num_evaluations']}")

    save_path = curriculum_manager.save()
    print(f"\n[保存] 课程数据已保存到: {save_path}")

    model_path = log_dir / "final_model"
    model.save(str(model_path))
    print(f"[保存] 模型已保存到: {model_path}")

    if api_server is not None:
        print("\n[API] API 服务器仍在运行，可以通过前端查看结果")
        print(f"[API] 按 Ctrl+C 停止 API 服务器")
        try:
            import time
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n[API] API 服务器已停止")

    print("\n" + "=" * 60)
    print("训练完成!")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Curriculum RL 课程学习训练示例",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--env",
        type=str,
        default="CartPole-v1",
        help="Gymnasium 环境名称",
    )

    parser.add_argument(
        "--strategy",
        type=str,
        default="performance",
        choices=["performance", "step", "threshold", "combined"],
        help="课程学习策略类型",
    )

    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=100000,
        help="总训练步数",
    )

    parser.add_argument(
        "--n-envs",
        type=int,
        default=4,
        help="并行环境数量",
    )

    parser.add_argument(
        "--eval-freq",
        type=int,
        default=5000,
        help="评估频率（步数）",
    )

    parser.add_argument(
        "--n-eval-episodes",
        type=int,
        default=5,
        help="每次评估的回合数",
    )

    parser.add_argument(
        "--log-dir",
        type=str,
        default="./results",
        help="日志和模型保存目录",
    )

    parser.add_argument(
        "--api-server",
        action="store_true",
        default=True,
        help="启用 API 服务器",
    )

    parser.add_argument(
        "--api-port",
        type=int,
        default=5000,
        help="API 服务器端口",
    )

    args = parser.parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
