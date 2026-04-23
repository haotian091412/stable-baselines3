import threading
import time
import gymnasium as gym
from typing import Dict, Optional, List
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from comparison_tool.monitor_callback import TrainingMonitorCallback
import multiprocessing as mp


def make_env_fn(env_name: str):
    def _init():
        return gym.make(env_name)
    return _init


class TrainingTask:
    def __init__(self, task_id: str, vecenv_type: str, n_envs: int, total_timesteps: int, env_name: str = 'CartPole-v1'):
        self.task_id = task_id
        self.vecenv_type = vecenv_type
        self.n_envs = n_envs
        self.total_timesteps = total_timesteps
        self.env_name = env_name
        self.status = 'pending'
        self.model = None
        self.env = None
        self.callback = None
        self.thread = None
        self.error = None
        self.stop_event = threading.Event()
        
    def create_env(self):
        env_fns = [make_env_fn(self.env_name) for _ in range(self.n_envs)]
        if self.vecenv_type == 'dummy':
            self.env = DummyVecEnv(env_fns)
        elif self.vecenv_type == 'subproc':
            start_method = 'spawn'
            try:
                ctx = mp.get_context(start_method)
                self.env = SubprocVecEnv(env_fns, start_method=start_method)
            except Exception as e:
                print(f"Warning: Could not use 'spawn' start method: {e}")
                self.env = SubprocVecEnv(env_fns)
        else:
            raise ValueError(f"Unknown vecenv type: {self.vecenv_type}")
    
    def run(self):
        try:
            self.status = 'running'
            self.stop_event.clear()
            
            self.create_env()
            self.callback = TrainingMonitorCallback(stop_event=self.stop_event)
            
            n_steps = 128
            batch_size = 64
            n_epochs = 4
            
            buffer_size = self.n_envs * n_steps
            if buffer_size % batch_size != 0:
                batch_size = 64
                while buffer_size % batch_size != 0 and batch_size > 1:
                    batch_size -= 1
            
            self.model = PPO(
                'MlpPolicy',
                self.env,
                verbose=0,
                n_steps=n_steps,
                batch_size=batch_size,
                n_epochs=n_epochs,
            )
            
            self.model.learn(
                total_timesteps=self.total_timesteps,
                callback=self.callback,
                progress_bar=False
            )
            
            if self.stop_event.is_set():
                self.status = 'stopped'
            else:
                self.status = 'completed'
        except Exception as e:
            self.status = 'error'
            self.error = str(e)
            import traceback
            traceback.print_exc()
        finally:
            if self.env:
                try:
                    self.env.close()
                except:
                    pass
    
    def stop(self):
        if self.status == 'running':
            self.stop_event.set()
            self.status = 'stopping'
            return True
        return False
    
    def get_metrics(self) -> Dict:
        if self.callback:
            return self.callback.get_metrics()
        return {
            'fps_history': [],
            'reward_history': [],
            'cpu_history': [],
            'current_timestep': 0
        }
    
    def get_summary(self) -> Dict:
        metrics = self.get_metrics()
        
        fps_values = [f['fps'] for f in metrics['fps_history']] if metrics['fps_history'] else [0]
        avg_fps = sum(fps_values) / len(fps_values) if fps_values else 0
        max_fps = max(fps_values) if fps_values else 0
        
        cpu_values = [c['cpu_percent'] for c in metrics['cpu_history']] if metrics['cpu_history'] else [0]
        avg_cpu = sum(cpu_values) / len(cpu_values) if cpu_values else 0
        
        reward_values = [r['mean_reward'] for r in metrics['reward_history']] if metrics['reward_history'] else [0]
        final_reward = reward_values[-1] if reward_values else 0
        
        return {
            'task_id': self.task_id,
            'vecenv_type': self.vecenv_type,
            'n_envs': self.n_envs,
            'total_timesteps': self.total_timesteps,
            'env_name': self.env_name,
            'status': self.status,
            'metrics': metrics,
            'summary': {
                'avg_fps': avg_fps,
                'max_fps': max_fps,
                'avg_cpu': avg_cpu,
                'final_reward': final_reward
            },
            'error': self.error
        }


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
            
            thread = threading.Thread(target=task.run)
            thread.daemon = True
            task.thread = thread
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
                if task.status in ['completed', 'error', 'stopped']
            ]
            for task_id in completed_ids:
                del self.tasks[task_id]
    
    def stop_task(self, task_id: str) -> bool:
        with self.lock:
            if task_id not in self.tasks:
                return False
            task = self.tasks[task_id]
            return task.stop()


train_manager = TrainManager()
