"""
Curriculum RL 系统测试脚本

此脚本用于测试课程学习系统的所有模块是否可以正常导入。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def test_imports():
    """测试所有模块是否可以正常导入"""
    print("测试 Curriculum RL 模块导入...\n")

    try:
        from stable_baselines3.curriculum import (
            CurriculumManager,
            CurriculumEnvWrapper,
            VecCurriculumWrapper,
            DataRecorder,
            TrainingRecord,
            StageTransition,
            BaseCurriculumStrategy,
            PerformanceBasedStrategy,
            StepBasedStrategy,
            CombinedStrategy,
            ThresholdBasedStrategy,
            DifficultyLevel,
            StageMetrics,
            CurriculumCallback,
            EvalCurriculumCallback,
            CurriculumAPIServer,
            create_default_api_server,
        )
        print("✅ 成功导入 curriculum 模块")
        print(f"   - 管理器: CurriculumManager, DataRecorder")
        print(f"   - 环境包装器: CurriculumEnvWrapper, VecCurriculumWrapper")
        print(f"   - 策略: BaseCurriculumStrategy, PerformanceBasedStrategy, StepBasedStrategy, CombinedStrategy, ThresholdBasedStrategy")
        print(f"   - 回调: CurriculumCallback, EvalCurriculumCallback")
        print(f"   - API: CurriculumAPIServer, create_default_api_server")
        print(f"   - 数据类型: DifficultyLevel, StageMetrics, StageTransition, TrainingRecord")
    except ImportError as e:
        print(f"❌ 导入 curriculum 模块失败: {e}")
        return False

    print("\n")

    try:
        from stable_baselines3.curriculum.strategies import (
            DifficultyLevel,
            StageMetrics,
            BaseCurriculumStrategy,
            PerformanceBasedStrategy,
            StepBasedStrategy,
            ThresholdBasedStrategy,
            CombinedStrategy,
        )

        difficulty_levels = [
            DifficultyLevel(level=0, name="Easy", noise_scale=0.0, constraint_level=0.0),
            DifficultyLevel(level=1, name="Medium", noise_scale=0.1, constraint_level=0.2),
            DifficultyLevel(level=2, name="Hard", noise_scale=0.2, constraint_level=0.4),
        ]

        strategy = PerformanceBasedStrategy(
            difficulty_levels=difficulty_levels,
            reward_threshold=0.8,
            success_rate_threshold=0.7,
            min_episodes=5,
        )

        print("✅ 成功创建策略实例")
        print(f"   - 策略类型: {strategy.__class__.__name__}")
        print(f"   - 当前难度级别: {strategy.current_level.level} - {strategy.current_level.name}")
        print(f"   - 最大难度级别: {strategy.max_level}")
        print(f"   - 奖励阈值: {strategy.reward_threshold}")
        print(f"   - 成功率阈值: {strategy.success_rate_threshold}")
    except Exception as e:
        print(f"❌ 创建策略实例失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    print("\n")

    try:
        from stable_baselines3.curriculum.data_recorder import DataRecorder

        recorder = DataRecorder(
            experiment_name="test_experiment",
            difficulty_levels=difficulty_levels,
            log_dir="./test_logs",
        )

        for i in range(10):
            recorder.record_episode(reward=100.0 + i * 10, success=i >= 8)

        metrics = recorder.record_stage_metrics(
            stage=0,
            difficulty_level=0,
            total_timesteps=1000,
        )

        print("✅ 成功创建数据记录器实例")
        print(f"   - 实验名称: {recorder.experiment_name}")
        print(f"   - 记录的指标: 平均奖励={metrics.mean_reward:.2f}, 成功率={metrics.success_rate:.2%}")
        print(f"   - 回合数: {metrics.episodes_count}")
    except Exception as e:
        print(f"❌ 创建数据记录器失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    print("\n")

    try:
        from stable_baselines3.curriculum.curriculum_manager import CurriculumManager

        manager = CurriculumManager(
            difficulty_levels=difficulty_levels,
            strategy=strategy,
            experiment_name="test_manager",
            log_dir="./test_logs",
        )

        for i in range(15):
            manager.record_episode(reward=150.0 + i * 5, success=i >= 10)

        manager.update_timesteps(2000)

        updated, reason = manager.evaluate_and_update()

        print("✅ 成功创建课程管理器实例")
        print(f"   - 当前阶段: {manager.current_stage}")
        print(f"   - 总步数: {manager.total_timesteps}")
        print(f"   - 是否更新难度: {'是' if updated else '否'}")
        if reason:
            print(f"   - 原因: {reason}")

        status = manager.get_status()
        print(f"   - 状态检查: 策略类型={status['strategy_type']}")
    except Exception as e:
        print(f"❌ 创建课程管理器失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    print("\n")

    try:
        from stable_baselines3.curriculum.api_server import CurriculumAPIServer, create_default_api_server

        server = create_default_api_server(log_dir="./test_logs", port=5001)

        print("✅ 成功创建 API 服务器实例")
        print(f"   - 端口: 5001")
        print(f"   - 管理器已初始化: {server.curriculum_manager is not None}")
    except Exception as e:
        print(f"❌ 创建 API 服务器失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    print("\n" + "=" * 60)
    print("✅ 所有测试通过!")
    print("=" * 60)
    print("\nCurriculum RL 系统已成功安装，可以正常使用。")
    print("\n使用方法:")
    print("  1. 运行训练示例: python examples/curriculum_training_example.py")
    print("  2. 启动前端: cd curriculum_dashboard && npm install && npm run dev")
    print("  3. 访问前端: http://localhost:3000")

    return True


if __name__ == "__main__":
    success = test_imports()
    sys.exit(0 if success else 1)
