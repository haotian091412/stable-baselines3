"""Policy Distillation Tool for Stable-Baselines3."""
from .distiller import PolicyDistiller
from .trainer import TeacherTrainer

__all__ = ["PolicyDistiller", "TeacherTrainer"]
