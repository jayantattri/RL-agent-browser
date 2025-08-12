#!/usr/bin/env python3
"""
Low-memory optimized training script for 8GB RAM systems.
"""

import argparse
import os
import sys
import gc
import psutil
from typing import Dict

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, StopTrainingOnMaxEpisodes
from stable_baselines3.common.monitor import Monitor
import gymnasium as gym

from qute_env import QuteEnv
from low_memory_config import LOW_MEMORY_TRAINING_CONFIG, ENV_CONFIG, get_low_memory_ppo_kwargs, print_memory_tips


def check_memory_usage() -> Dict[str, float]:
    """Check current system memory usage."""
    memory = psutil.virtual_memory()
    return {
        "ram_used_gb": memory.used / (1024**3),
        "ram_total_gb": memory.total / (1024**3),
        "ram_percent": memory.percent,
        "available_gb": memory.available / (1024**3)
    }

def create_low_memory_env(api_url: str = "http://localhost:8888") -> gym.Env:
    """Create environment optimized for low memory usage."""
    env = QuteEnv(
        api_url=api_url,
        max_elements=ENV_CONFIG["max_elements"],
        include_screenshot=ENV_CONFIG["include_screenshot"],
        timeout=ENV_CONFIG["timeout"]
    )
    os.makedirs("logs", exist_ok=True)
    env = Monitor(env, "logs/low_memory_training")
    return env

def train_low_memory(total_timesteps: int = 50000, save_dir: str = "models_low_mem"):
    """Train PPO agent with low memory optimizations."""
    
    # Check initial memory
    mem_info = check_memory_usage()
    print(f"🔍 Initial Memory: {mem_info['ram_used_gb']:.1f}GB / {mem_info['ram_total_gb']:.1f}GB ({mem_info['ram_percent']:.1f}%)")
    
    if mem_info["ram_percent"] > 75:
        print("⚠️  WARNING: High memory usage! Consider closing other applications.")
        
    if mem_info["available_gb"] < 2.0:
        print("❌ ERROR: Less than 2GB available RAM. Training may fail.")
        return
    
    os.makedirs(save_dir, exist_ok=True)
    
    print("🚀 Creating environment...")
    env = create_low_memory_env()
    
    print("🧪 Testing environment...")
    obs, info = env.reset()
    print(f"✅ Environment ready! Elements: {len(obs['elements'])}")
    
    gc.collect()  # Force garbage collection
    
    print("🤖 Creating PPO model with low-memory configuration...")
    model = PPO(env=env, **get_low_memory_ppo_kwargs())
    
    callbacks = [
        CheckpointCallback(
            save_freq=LOW_MEMORY_TRAINING_CONFIG["save_freq"],
            save_path=save_dir,
            name_prefix="qute_low_mem"
        ),
        StopTrainingOnMaxEpisodes(max_episodes=100, verbose=1)
    ]
    
    print(f"🎯 Starting training for {total_timesteps} timesteps...")
    
    try:
        model.learn(total_timesteps=total_timesteps, callback=callbacks, progress_bar=True)
        model.save(os.path.join(save_dir, "qute_final_low_mem"))
        print("✅ Training completed!")
        
    except KeyboardInterrupt:
        model.save(os.path.join(save_dir, "qute_interrupted_low_mem"))
        print("💾 Model saved before exit")
        
    finally:
        env.close()
        gc.collect()

def main():
    parser = argparse.ArgumentParser(description="Low-memory RL training for Qutebrowser")
    parser.add_argument("--mode", choices=["train", "test", "check"], default="train")
    parser.add_argument("--timesteps", type=int, default=50000)
    
    args = parser.parse_args()
    
    if args.mode == "check":
        print_memory_tips()
        mem_info = check_memory_usage()
        print(f"\n📊 MEMORY STATUS:")
        print(f"RAM: {mem_info['ram_used_gb']:.1f}GB / {mem_info['ram_total_gb']:.1f}GB ({mem_info['ram_percent']:.1f}%)")
        print(f"Available: {mem_info['available_gb']:.1f}GB")
        
        if mem_info["available_gb"] >= 4.0:
            print("✅ Sufficient memory for training")
        elif mem_info["available_gb"] >= 2.0:
            print("⚠️  Low memory - training possible but risky")
        else:
            print("❌ Insufficient memory - close other applications first")
            
    elif args.mode == "train":
        print("🎯 LOW-MEMORY TRAINING MODE")
        train_low_memory(total_timesteps=args.timesteps)

if __name__ == "__main__":
    main()
