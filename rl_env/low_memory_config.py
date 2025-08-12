#!/usr/bin/env python3
"""
Low-memory configuration for 8GB RAM systems.
Optimized settings for training RL agents on resource-constrained devices.
"""

# Optimized training configuration for 8GB RAM
LOW_MEMORY_TRAINING_CONFIG = {
    # PPO Model Configuration
    "policy": "MlpPolicy",
    "learning_rate": 3e-4,
    "n_steps": 128,        # Reduced from 2048 (16x less memory)
    "batch_size": 32,      # Reduced from 64 (2x less memory) 
    "n_epochs": 4,         # Reduced from 10 (2.5x less memory)
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.01,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "target_kl": None,
    
    # Memory optimizations
    "device": "cpu",       # Use CPU instead of GPU to save VRAM
    "verbose": 0,          # Reduce logging overhead
    
    # Training parameters
    "total_timesteps": 50000,    # Reduced from 100k for faster training
    "save_freq": 5000,           # Save less frequently
    "eval_freq": 10000,          # Evaluate less frequently
}

# Qutebrowser memory optimizations
QUTEBROWSER_LOW_MEMORY_ARGS = [
    "--temp-basedir",                    # Use temporary profile
    "--disable-gpu",                     # Disable GPU acceleration
    "--memory-pressure-off",             # Disable memory pressure handling
    "--max_old_space_size=512",         # Limit JavaScript heap to 512MB
    "--enable-rl-api",
    "--debug",
]

# Environment optimizations
ENV_CONFIG = {
    "max_elements": 50,          # Reduced from 100 (2x less memory per observation)
    "include_screenshot": False, # Disable screenshots to save memory
    "timeout": 10,               # Shorter timeouts
    "observation_history": 1,    # Don't keep observation history
}

# System-level optimizations
SYSTEM_OPTIMIZATIONS = {
    "swap_usage": "Enable swap file (4-8GB) as safety buffer",
    "close_apps": "Close unnecessary applications before training",
    "browser_tabs": "Keep only 1-2 tabs open in Qutebrowser",
    "monitoring": "Use htop/Activity Monitor to watch memory usage",
}

def get_low_memory_ppo_kwargs():
    """Get PPO configuration optimized for low memory."""
    return {k: v for k, v in LOW_MEMORY_TRAINING_CONFIG.items() 
            if k not in ["total_timesteps", "save_freq", "eval_freq"]}

def print_memory_tips():
    """Print memory optimization tips."""
    print("🔧 LOW MEMORY OPTIMIZATION TIPS:")
    print("")
    print("1. BEFORE TRAINING:")
    print("   - Close all unnecessary applications")
    print("   - Enable swap file if not already enabled")
    print("   - Run: sudo purge (macOS) to clear caches")
    print("")
    print("2. QUTEBROWSER SETTINGS:")
    print("   - Use --temp-basedir for clean profile")
    print("   - Keep only 1 tab open")
    print("   - Disable extensions and plugins")
    print("")
    print("3. TRAINING SETTINGS:")
    print("   - Use smaller batch sizes (32 instead of 64)")
    print("   - Reduce n_steps (128 instead of 2048)")
    print("   - Train for fewer timesteps initially")
    print("   - Disable screenshot observations")
    print("")
    print("4. MONITORING:")
    print("   - Watch memory usage: htop or Activity Monitor")
    print("   - Stop training if memory > 90%")
    print("   - Consider training in shorter sessions")

if __name__ == "__main__":
    print_memory_tips()
