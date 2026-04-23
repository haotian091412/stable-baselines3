import threading
import time
import gymnasium as gym
from typing import Dict, Optional, List
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv


def make_env_fn(env_name: str):
    def _init():
        return gym.make(env_name)
    return _init


class TrainingMetrics:
    def __init__(self):
        self.fps_history = []
        self.reward_history = []
        self.cpu_history = []
        self.current_timestep = 0
        
    def update(self, fps_data: List[Dict], reward_data: List[Dict], cpu_data: List[Dict], timestep: int):
        self.fps_history = fps_data
        self.reward_history = reward_data
        self.cpu_history = cpu_data
        self.current_timestep = timestep


class TrainingTask:
    def __init__(self, task_id: str, vecenv_type: str, n_envs: int, total_timesteps: int, env_name: str = 'CartPole-v1'):
        self.task_id = task_id
        self.vecenv_type = vecenv_type
        self.n_envs = n_envs
        self.total_timesteps = total_timesteps
        self.env_name = env_name
        self.status = 'pending'
        self.error = None
        self.metrics = TrainingMetrics()
        self._model_ref = None
        self._env_ref = None
        
    def get_summary(self) -> Dict:
        metrics_data = {
            'fps_history': self.metrics.fps_history,
            'reward_history': self.metrics.reward_history,
            'cpu_history': self.metrics.cpu_history,
            'current_timestep': self.metrics.current_timestep
        }
        
        fps_values = [f['fps'] for f in metrics_data['fps_history']] if metrics_data['fps_history'] else [0]
        avg_fps = sum(fps_values) / len(fps_values) if fps_values else 0
        max_fps = max(fps_values) if fps_values else 0
        
        cpu_values = [c['cpu_percent'] for c in metrics_data['cpu_history']] if metrics_data['cpu_history'] else [0]
        avg_cpu = sum(cpu_values) / len(cpu_values) if cpu_values else 0
        
        reward_values = [r['mean_reward'] for r in metrics_data['reward_history']] if metrics_data['reward_history'] else [0]
        final_reward = reward_values[-1] if reward_values else 0
        
        return {
            'task_id': self.task_id,
            'vecenv_type': self.vecenv_type,
            'n_envs': self.n_envs,
            'total_timesteps': self.total_timesteps,
            'env_name': self.env_name,
            'status': self.status,
            'metrics': metrics_data,
            'summary': {
                'avg_fps': avg_fps,
                'max_fps': max_fps,
                'avg_cpu': avg_cpu,
                'final_reward': final_reward
            },
            'error': self.error
        }


def run_training(task: TrainingTask):
    import time
    import psutil
    import numpy as np
    from stable_baselines3.common.callbacks import BaseCallback
    
    class MonitorCallback(BaseCallback):
        def __init__(self, metrics: TrainingMetrics, verbose: int = 0):
            super().__init__(verbose)
            self.metrics = metrics
            self.start_time = None
            self.last_timesteps = 0
            self._fps_history = []
            self._reward_history = []
            self._cpu_history = []
            
        def _on_training_start(self) -> None:
            self.start_time = time.time()
            self.last_timesteps = 0
            
        def _on_step(self) -> bool:
            current_time = time.time()
            elapsed = current_time - self.start_time
            
            if elapsed > 0:
                total_timesteps = self.num_timesteps
                fps = (total_timesteps - self.last_timesteps) / elapsed if elapsed > 0 else 0
                self._fps_history.append({
                    'timestep': total_timesteps,
                    'fps': fps,
                    'time': elapsed
                })
                
                cpu_percent = psutil.cpu_percent(interval=0.1)
                self._cpu_history.append({
                    'timestep': total_timesteps,
                    'cpu_percent': cpu_percent,
                    'time': elapsed
                })
                
                self.last_timesteps = total_timesteps
                self.start_time = current_time
                
                self.metrics.update(
                    self._fps_history,
                    self._reward_history,
                    self._cpu_history,
                    total_timesteps
                )
                
            return True
        
        def _on_rollout_end(self) -> None:
            if hasattr(self.model, 'ep_info_buffer') and self.model.ep_info_buffer:
                ep_rews = [ep_info['r'] for ep_info in self.model.ep_info_buffer]
                if ep_rews:
                    mean_reward = np.mean(ep_rews)
                    self._reward_history.append({
                        'timestep': self.num_timesteps,
                        'mean_reward': float(mean_reward)
                    })
                    
                    self.metrics.update(
                        self._fps_history,
                        self._reward_history,
                        self._cpu_history,
                        self.num_timesteps
                    )
    
    try:
        task.status = 'running'
        
        env_fns = [make_env_fn(task.env_name) for _ in range(task.n_envs)]
        
        if task.vecenv_type == 'dummy':
            env = DummyVecEnv(env_fns)
        elif task.vecenv_type == 'subproc':
            env = SubprocVecEnv(env_fns, start_method='forkserver')
        else:
            raise ValueError(f"Unknown vecenv type: {task.vecenv_type}")
        
        callback = MonitorCallback(task.metrics)
        
        model = PPO(
            'MlpPolicy',
            env,
            verbose=0,
            n_steps=128,
            batch_size=64,
            n_epochs=4,
        )
        
        model.learn(
            total_timesteps=task.total_timesteps,
            callback=callback,
            progress_bar=False
        )
        
        env.close()
        task.status = 'completed'
        
    except Exception as e:
        task.status = 'error'
        task.error = str(e)
        import traceback
        traceback.print_exc()
        try:
            if 'env' in locals():
                env.close()
        except:
            pass


class TrainManager:
    def __init__(self):
        self.tasks: Dict[str, TrainingTask] = {}
        self.lock = threading.Lock()
        
    def create_task(self, vecenv_type: str, n_envs: int, total_timesteps: int, env_name: str = 'CartPole-v1') -> str:
        task_id = f"{vecenv_type}_{n_envs}_{int(time.time())}"
        
        with self.lock:
            task = TrainingTask(task_id, vecenv_type, n_envs, total_timesteps, env_name)
            self.tasks[task_id] = task
        
        return task_id
    
    def start_task(self, task_id: str) -> bool:
        with self.lock:
            if task_id not in self.tasks:
                return False
            
            task = self.tasks[task_id]
            if task.status != 'pending':
                return False
            
            thread = threading.Thread(target=run_training, args=(task,))
            thread.daemon = True
            thread.start()
            
            return True
    
    def create_and_start(self, vecenv_type: str, n_envs: int, total_timesteps: int, env_name: str = 'CartPole-v1') -> str:
        task_id = self.create_task(vecenv_type, n_envs, total_timesteps, env_name)
        self.start_task(task_id)
        return task_id
    
    def get_task(self, task_id: str) -> Optional[TrainingTask]:
        with self.lock:
            return self.tasks.get(task_id)
    
    def get_all_tasks(self) -> List[Dict]:
        with self.lock:
            return [task.get_summary() for task in self.tasks.values()]
    
    def clear_completed_tasks(self):
        with self.lock:
            completed_ids = [
                task_id for task_id, task in self.tasks.items()
                if task.status in ['completed', 'error']
            ]
            for task_id in completed_ids:
                del self.tasks[task_id]
    
    def stop_task(self, task_id: str) -> bool:
        with self.lock:
            if task_id not in self.tasks:
                return False
            task = self.tasks[task_id]
            if task.status == 'running':
                task.status = 'stopped'
                return True
            return False


train_manager = TrainManager()
