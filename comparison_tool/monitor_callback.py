import time
import psutil
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
import threading


class TrainingMonitorCallback(BaseCallback):
    def __init__(self, stop_event: threading.Event = None, verbose: int = 0):
        super().__init__(verbose)
        self.fps_history = []
        self.reward_history = []
        self.cpu_history = []
        self.timesteps_history = []
        self.start_time = None
        self.last_timesteps = 0
        self.stop_event = stop_event
        
    def _on_training_start(self) -> None:
        self.start_time = time.time()
        self.last_timesteps = 0
        
    def _on_step(self) -> bool:
        if self.stop_event and self.stop_event.is_set():
            return False
        
        current_time = time.time()
        elapsed = current_time - self.start_time
        
        if elapsed > 0:
            total_timesteps = self.num_timesteps
            fps = (total_timesteps - self.last_timesteps) / elapsed if elapsed > 0 else 0
            self.fps_history.append({
                'timestep': total_timesteps,
                'fps': fps,
                'time': elapsed
            })
            
            cpu_percent = psutil.cpu_percent(interval=0.05)
            self.cpu_history.append({
                'timestep': total_timesteps,
                'cpu_percent': cpu_percent,
                'time': elapsed
            })
            
            self.last_timesteps = total_timesteps
            self.start_time = current_time
            
        return True
    
    def _on_rollout_end(self) -> None:
        if hasattr(self.model, 'ep_info_buffer') and self.model.ep_info_buffer:
            ep_rews = [ep_info['r'] for ep_info in self.model.ep_info_buffer]
            if ep_rews:
                mean_reward = np.mean(ep_rews)
                self.reward_history.append({
                    'timestep': self.num_timesteps,
                    'mean_reward': float(mean_reward)
                })
                self.timesteps_history.append(self.num_timesteps)
                
    def get_metrics(self) -> dict:
        return {
            'fps_history': self.fps_history,
            'reward_history': self.reward_history,
            'cpu_history': self.cpu_history,
            'current_timestep': self.num_timesteps if self.num_timesteps else 0
        }
