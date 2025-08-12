#!/usr/bin/env python3
"""
Low-memory optimized training script for 8GB RAM systems.
Based on train_qute.py but with memory-conscious configurations.
"""

import argparse
import os
import sys
import gc
import psutil
from typing import Dict, Any

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import (
    CheckpointCallback, 
    EvalCallback,
    StopTrainingOnMaxEpisodes
)
from stable_baselines3.common.monitor import Monitor
import gymnasium as gym

from qute_env import QuteEnv
from low_memory_config import (
    LOW_MEMORY_TRAINING_CONFIG, 
    ENV_CONFIG,
    get_low_memory_ppo_kwargs,
    print_memory_tips
)


def check_memory_usage() -> Dict[str, float]:
    """Check current system memory usage."""
    memory = psutil.virtual_memory()
    swap = psutil.swap_memory()
    
    return {
        "ram_used_gb": memory.used / (1024**3),
        "ram_total_gb": memory.total / (1024**3),
        "ram_percent": memory.percent,
        "swap_used_gb": swap.used / (1024**3),
        "swap_total_gb": swap.total / (1024**3),
        "available_gb": memory.available / (1024**3)
    }

def force_garbage_collection():
    """Force garbage collection to free memory."""
    gc.collect()

def create_low_memory_env(api_url: str = "http://localhost:8888") -> gym.Env:
    """Create environment optimized for low memory usage."""
    env = QuteEnv(
        api_url=api_url,
        max_elements=ENV_CONFIG["max_elements"],
        include_screenshot=ENV_CONFIG["include_screenshot"],
        timeout=ENV_CONFIG["timeout"]
    )
    
    # Wrap with Monitor for episode tracking
    env = Monitor(env, "logs/low_memory_training")
    return env

def train_low_memory(
    total_timesteps: int = 50000,
    save_dir: str = "models_low_mem",
    log_dir: str = "logs_low_mem"
):
    """Train PPO agent with low memory optimizations."""
    
    # Check initial memory
    mem_info = check_memory_usage()
    print(f"🔍 Initial Memory: {mem_info['ram_used_gb']:.1f}GB / {mem_info['ram_total_gb']:.1f}GB ({mem_info['ram_percent']:.1f}%)")
    
    if mem_info["ram_percent"] > 75:
        print("⚠️  WARNING: High memory usage detected! Consider closing other applications.")
        
    if mem_info["available_gb"] < 2.0:
        print("❌ ERROR: Less than 2GB available RAM. Training may fail.")
        return
    
    # Create directories
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    
    print("🚀 Creating environment...")
    env = create_low_memory_env()
    
    # Test environment
    print("🧪 Testing environment...")
    obs, info = env.reset()
    print(f"✅ Environment ready! Observation space: {env.observation_space}")
    
    # Force garbage collection before training
    force_garbage_collection()
    
    # Create PPO model with low-memory settings
    print("🤖 Creating PPO model with low-memory configuration...")
    model = PPO(
        env=env,
        tensorboard_log=log_dir,
        **get_low_memory_ppo_kwargs()
    )
    
    # Setup callbacks
    callbacks = [
        CheckpointCallback(
            save_freq=LOW_MEMORY_TRAINING_CONFIG["save_freq"],
            save_path=save_dir,
            name_prefix="qute_low_mem"
        ),
        StopTrainingOnMaxEpisodes(max_episodes=100, verbose=1)  # Safety stop
    ]
    
    print(f"🎯 Starting training for {total_timesteps} timesteps...")
    print("💡 Monitor memory usage and stop if system becomes unresponsive!")
    
    try:
        # Train with memory monitoring
        model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            progress_bar=True
        )
        
        # Save final model
        final_path = os.path.join(save_dir, "qute_final_low_mem")
        model.save(final_path)
        print(f"✅ Training completed! Model saved to {final_path}")
        
    except KeyboardInterrupt:
        print("\n⏹️  Training interrupted by user")
        model.save(os.path.join(save_dir, "qute_interrupted_low_mem"))
        print("💾 Model saved before exit")
        
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        model.save(os.path.join(save_dir, "qute_error_low_mem"))
        print("💾 Model saved before error exit")
        
    finally:
        # Cleanup
        env.close()
        force_garbage_collection()
        
        # Final memory check
        final_mem = check_memory_usage()
        print(f"🏁 Final Memory: {final_mem['ram_used_gb']:.1f}GB / {final_mem['ram_total_gb']:.1f}GB ({final_mem['ram_percent']:.1f}%)")

def test_low_memory(model_path: str):
    """Test trained model with low memory configuration."""
    
    print(f"🧪 Testing model: {model_path}")
    
    # Create environment
    env = create_low_memory_env()
    
    try:
        # Load model
        model = PPO.load(model_path)
        print("✅ Model loaded successfully")
        
        # Run test episodes
        for episode in range(3):
            obs, info = env.reset()
            total_reward = 0
            steps = 0
            
            print(f"\n🎮 Episode {episode + 1}")
            
            for step in range(100):  # Max 100 steps per episode
                action, _states = model.predict(obs, deterministic=True)
                obs, reward, done, truncated, info = env.step(action)
                total_reward += reward
                steps += 1
                
                if done or truncated:
                    break
                    
            print(f"📊 Episode {episode + 1}: {steps} steps, reward: {total_reward:.2f}")
            
    except Exception as e:
        print(f"❌ Test failed: {e}")
        
    finally:
        env.close()

def main():
    parser = argparse.ArgumentParser(description="Low-memory RL training for Qutebrowser")
    parser.add_argument("--mode", choices=["train", "test", "check"], default="train",
                        help="Mode: train model, test model, or check memory")
    parser.add_argument("--timesteps", type=int, default=50000,
                        help="Total training timesteps (default: 50000)")
    parser.add_argument("--model", type=str, default="models_low_mem/qute_final_low_mem",
                        help="Model path for testing")
    
    args = parser.parse_args()
    
    if args.mode == "check":
        print_memory_tips()
        mem_info = check_memory_usage()
        print(f"\n📊 CURRENT MEMORY STATUS:")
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
        print_memory_tips()
        train_low_memory(total_timesteps=args.timesteps)
        
    elif args.mode == "test":
        print("🧪 LOW-MEMORY TESTING MODE")
        test_low_memory(args.model)

if __name__ == "__main__":
    main()
