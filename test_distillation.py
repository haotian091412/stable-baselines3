#!/usr/bin/env python3
"""Test script to diagnose distillation issues."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch as th
print(f"PyTorch version: {th.__version__}")
print(f"CUDA available: {th.cuda.is_available()}")

print("\n=== Testing TeacherTrainer ===")
from distillation.trainer import TeacherTrainer

try:
    trainer = TeacherTrainer(
        env_id="CartPole-v1",
        algo="PPO",
        n_envs=2,
        log_dir="./test_logs",
    )
    print("TeacherTrainer created successfully")
    
    def progress_callback(info):
        print(f"Progress: {info.get('progress', 0):.2%} - {info.get('timesteps', 0)} steps")
    
    print("\nStarting quick training test (1000 steps)...")
    teacher_model, rewards = trainer.train(
        total_timesteps=1000,
        policy_kwargs={"net_arch": [32, 32]},
        learning_rate=3e-4,
        progress_callback=progress_callback,
    )
    print(f"Training completed. Got {len(rewards)} reward records")
    
    print("\nEvaluating teacher...")
    mean_reward, std_reward = trainer.evaluate(n_eval_episodes=3)
    print(f"Teacher mean reward: {mean_reward:.2f} +/- {std_reward:.2f}")
    
except Exception as e:
    print(f"ERROR in TeacherTrainer: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n=== Testing PolicyDistiller ===")
from distillation.distiller import PolicyDistiller

try:
    distiller = PolicyDistiller(
        teacher_model=teacher_model,
        env_id="CartPole-v1",
        log_dir="./test_logs",
    )
    print("PolicyDistiller created successfully")
    
    print("\nCollecting demonstrations (200 steps)...")
    demos = distiller.collect_demonstrations(n_timesteps=200)
    print(f"Collected {len(demos['observations'])} observations")
    print(f"Observations shape: {demos['observations'].shape}")
    print(f"Teacher actions shape: {demos['teacher_actions'].shape}")
    
    print("\nCreating student model...")
    distiller.create_student(net_arch=[16, 16])
    student_size = distiller.get_student_size()
    print(f"Student size: {student_size['params']} parameters")
    
    def student_progress_callback(info):
        print(f"Student training: Epoch {info.get('epoch', 0)}/{info.get('total_epochs', 0)}, Loss: {info.get('loss', 0):.6f}")
    
    print("\nTraining student (10 epochs)...")
    student_model, loss_history = distiller.train_student(
        demonstrations=demos,
        n_epochs=10,
        batch_size=32,
        learning_rate=1e-3,
        loss_type="MSE",
        progress_callback=student_progress_callback,
    )
    print(f"Student training completed. {len(loss_history)} epochs")
    
    print("\nEvaluating student...")
    student_mean, student_std = distiller.evaluate_student(n_eval_episodes=3)
    print(f"Student mean reward: {student_mean:.2f} +/- {student_std:.2f}")
    
    print("\nComparing actions...")
    comparisons = distiller.compare_actions(n_steps=10)
    match_count = sum(1 for c in comparisons if c['match'])
    print(f"Action match rate: {match_count}/{len(comparisons)} = {match_count/len(comparisons):.1%}")
    
except Exception as e:
    print(f"ERROR in PolicyDistiller: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n=== All tests passed! ===")
trainer.close()
distiller.close()
