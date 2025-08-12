"""Training script for Qutebrowser RL environment using PPO.

This script demonstrates how to train a reinforcement learning agent 
to control Qutebrowser using Stable-Baselines3.
"""

import os
import time
import argparse
import logging
from typing import Dict, Any
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback, CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from qute_env import QuteEnv, make_simple_task_env


class QuteBrowserCallback(BaseCallback):
    """Custom callback for logging Qutebrowser-specific metrics."""
    
    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.successful_episodes = 0
        self.navigation_successes = 0
        
    def _on_step(self) -> bool:
        # Log episode statistics when episode ends
        if self.locals.get('dones', [False])[0]:
            info = self.locals.get('infos', [{}])[0]
            episode_reward = info.get('episode_reward', 0.0)
            step_count = info.get('step_count', 0)
            terminated = info.get('terminated', False)
            
            self.episode_rewards.append(episode_reward)
            self.episode_lengths.append(step_count)
            
            # Check if this was a successful episode
            if terminated and episode_reward > 5.0:  # Task completion threshold
                self.successful_episodes += 1
                self.navigation_successes += 1
                
            # Log every 10 episodes
            if len(self.episode_rewards) % 10 == 0:
                avg_reward = np.mean(self.episode_rewards[-10:])
                avg_length = np.mean(self.episode_lengths[-10:])
                success_rate = self.navigation_successes / len(self.episode_rewards)
                
                self.logger.record("rollout/ep_rew_mean_10", avg_reward)
                self.logger.record("rollout/ep_len_mean_10", avg_length)
                self.logger.record("rollout/success_rate", success_rate)
                self.logger.record("rollout/navigation_successes", self.navigation_successes)
                
                if self.verbose > 0:
                    print(f"Episodes: {len(self.episode_rewards)}, "
                          f"Avg Reward (10): {avg_reward:.3f}, "
                          f"Avg Length (10): {avg_length:.1f}, "
                          f"Success Rate: {success_rate:.2%}, "
                          f"Navigation Successes: {self.navigation_successes}")
                    
        return True


def create_env(api_url: str = "http://127.0.0.1:8888", **kwargs) -> QuteEnv:
    """Create and configure the environment."""
    env = make_simple_task_env(api_url=api_url, **kwargs)
    env = Monitor(env)  # Wrap with Monitor for statistics
    return env


def train_agent(
    total_timesteps: int = 100000,
    api_url: str = "http://127.0.0.1:8888",
    log_dir: str = "./logs",
    model_save_path: str = "./models/qute_ppo",
    eval_freq: int = 5000,
    n_eval_episodes: int = 5,
    save_freq: int = 10000,
    verbose: int = 1,
    **env_kwargs
) -> PPO:
    """Train a PPO agent on the Qutebrowser environment.
    
    Args:
        total_timesteps: Total number of training timesteps
        api_url: URL for the Qutebrowser RL API
        log_dir: Directory for tensorboard logs
        model_save_path: Path to save the trained model
        eval_freq: Frequency of evaluation in timesteps
        n_eval_episodes: Number of episodes for evaluation
        save_freq: Frequency of model saving in timesteps
        verbose: Verbosity level
        **env_kwargs: Additional environment arguments
        
    Returns:
        Trained PPO model
    """
    # Create directories
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    logger.info("Creating training environment...")
    
    # Create training environment
    train_env = create_env(api_url=api_url, **env_kwargs)
    
    # Create evaluation environment
    eval_env = create_env(api_url=api_url, **env_kwargs)
    
    logger.info("Initializing PPO model...")
    
    # PPO hyperparameters optimized for browser control
    model = PPO(
        "MultiInputPolicy",  # For dict observation space
        train_env,
        verbose=verbose,
        tensorboard_log=log_dir,
        learning_rate=3e-4,
        n_steps=2048,      # Collect 2048 steps before update
        batch_size=64,     # Batch size for training
        n_epochs=10,       # Number of epochs per update
        gamma=0.99,        # Discount factor
        gae_lambda=0.95,   # GAE parameter
        clip_range=0.2,    # PPO clip range
        ent_coef=0.01,     # Entropy coefficient
        vf_coef=0.5,       # Value function coefficient
        max_grad_norm=0.5, # Gradient clipping
        device="cpu"       # Use CPU for stability
    )
    
    # Setup callbacks
    callbacks = []
    
    # Custom callback for Qutebrowser metrics
    qute_callback = QuteBrowserCallback(verbose=verbose)
    callbacks.append(qute_callback)
    
    # Checkpoint callback for regular saving
    checkpoint_callback = CheckpointCallback(
        save_freq=save_freq,
        save_path=os.path.dirname(model_save_path),
        name_prefix="qute_ppo_checkpoint"
    )
    callbacks.append(checkpoint_callback)
    
    # Evaluation callback
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=os.path.dirname(model_save_path),
        log_path=log_dir,
        eval_freq=eval_freq,
        n_eval_episodes=n_eval_episodes,
        deterministic=True,
        render=False
    )
    callbacks.append(eval_callback)
    
    logger.info(f"Starting training for {total_timesteps} timesteps...")
    logger.info(f"Model will be saved every {save_freq} steps")
    logger.info(f"Evaluation every {eval_freq} steps with {n_eval_episodes} episodes")
    
    # Train the model
    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            tb_log_name="qute_ppo_run",
            progress_bar=True
        )
        
        logger.info(f"Training completed! Saving final model to {model_save_path}")
        model.save(model_save_path)
        
        # Save additional info
        with open(f"{model_save_path}_info.txt", "w") as f:
            f.write(f"Training completed\n")
            f.write(f"Total timesteps: {total_timesteps}\n")
            f.write(f"Final episodes: {len(qute_callback.episode_rewards)}\n")
            f.write(f"Success rate: {qute_callback.navigation_successes / max(1, len(qute_callback.episode_rewards)):.2%}\n")
            f.write(f"Average reward: {np.mean(qute_callback.episode_rewards[-10:]):.3f}\n")
        
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        interrupted_path = f"{model_save_path}_interrupted"
        logger.info(f"Saving current model to {interrupted_path}")
        model.save(interrupted_path)
        
    except Exception as e:
        logger.error(f"Training failed with error: {e}")
        raise
        
    return model


def test_trained_agent(
    model_path: str,
    api_url: str = "http://127.0.0.1:8888",
    n_episodes: int = 5,
    render: bool = True,
    deterministic: bool = True,
    **env_kwargs
) -> None:
    """Test a trained agent.
    
    Args:
        model_path: Path to the saved model
        api_url: URL for the Qutebrowser RL API  
        n_episodes: Number of test episodes
        render: Whether to render the environment
        deterministic: Whether to use deterministic actions
        **env_kwargs: Additional environment arguments
    """
    logger = logging.getLogger(__name__)
    
    logger.info(f"Loading model from {model_path}")
    
    try:
        model = PPO.load(model_path)
    except FileNotFoundError:
        logger.error(f"Model file not found: {model_path}")
        logger.info("Available models:")
        model_dir = os.path.dirname(model_path)
        if os.path.exists(model_dir):
            for f in os.listdir(model_dir):
                if f.endswith('.zip'):
                    logger.info(f"  {os.path.join(model_dir, f)}")
        return
    
    logger.info("Creating test environment...")
    env = create_env(api_url=api_url, **env_kwargs)
    
    logger.info(f"Testing agent for {n_episodes} episodes...")
    
    episode_rewards = []
    episode_lengths = []
    successful_episodes = 0
    
    for episode in range(n_episodes):
        obs, info = env.reset()
        episode_reward = 0
        step_count = 0
        
        logger.info(f"\n--- Episode {episode + 1} ---")
        
        while True:
            # Get action from trained model
            action, _states = model.predict(obs, deterministic=deterministic)
            
            # Take step
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            step_count += 1
            
            # Log action details
            action_info = info.get('action_result', {})
            if info.get('element_id') is not None:
                logger.info(f"  Step {step_count}: Clicked element {info['element_id']} "
                           f"(reward: {reward:.3f})")
            elif info.get('command'):
                logger.info(f"  Step {step_count}: {info['command']} "
                           f"(reward: {reward:.3f})")
                
            if render:
                time.sleep(0.8)  # Slow down for human observation
                
            if terminated or truncated:
                if terminated and episode_reward > 5.0:
                    successful_episodes += 1
                    logger.info(f"  ✓ Episode completed successfully!")
                else:
                    logger.info(f"  ✗ Episode ended without success")
                break
                
        episode_rewards.append(episode_reward)
        episode_lengths.append(step_count)
        
        logger.info(f"  Final reward: {episode_reward:.3f}, Steps: {step_count}")
                   
    avg_reward = np.mean(episode_rewards)
    avg_length = np.mean(episode_lengths)
    success_rate = successful_episodes / n_episodes
    
    logger.info(f"\n=== Test Results ===")
    logger.info(f"Episodes: {n_episodes}")
    logger.info(f"Average Reward: {avg_reward:.3f} ± {np.std(episode_rewards):.3f}")
    logger.info(f"Average Length: {avg_length:.1f} ± {np.std(episode_lengths):.1f}")
    logger.info(f"Success Rate: {success_rate:.2%} ({successful_episodes}/{n_episodes})")
    logger.info(f"Reward Range: {min(episode_rewards):.3f} to {max(episode_rewards):.3f}")


def main():
    """Main training script."""
    parser = argparse.ArgumentParser(description="Train RL agent for Qutebrowser")
    parser.add_argument("--mode", choices=["train", "test"], default="train",
                      help="Whether to train or test the agent")
    parser.add_argument("--timesteps", type=int, default=50000,
                      help="Number of training timesteps")
    parser.add_argument("--api-url", default="http://127.0.0.1:8888",
                      help="Qutebrowser RL API URL")
    parser.add_argument("--log-dir", default="./logs",
                      help="Directory for logs")
    parser.add_argument("--model-path", default="./models/qute_ppo",
                      help="Path to save/load model")
    parser.add_argument("--eval-freq", type=int, default=5000,
                      help="Evaluation frequency")
    parser.add_argument("--save-freq", type=int, default=10000,
                      help="Model save frequency")
    parser.add_argument("--test-episodes", type=int, default=5,
                      help="Number of test episodes")
    parser.add_argument("--verbose", type=int, default=1,
                      help="Verbosity level")
    parser.add_argument("--max-steps", type=int, default=50,
                      help="Maximum steps per episode")
    parser.add_argument("--max-elements", type=int, default=50,
                      help="Maximum DOM elements to track")
    parser.add_argument("--include-screenshot", action="store_true",
                      help="Include screenshots in observations")
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    logger = logging.getLogger(__name__)
    
    # Environment kwargs
    env_kwargs = {
        'max_steps': args.max_steps,
        'max_elements': args.max_elements,
        'include_screenshot': args.include_screenshot,
    }
    
    # Check if Qutebrowser API is available
    try:
        import requests
        response = requests.get(f"{args.api_url}/state", timeout=5.0)
        if response.status_code != 200:
            raise Exception(f"API returned status {response.status_code}")
        logger.info("✓ Successfully connected to Qutebrowser RL API")
    except Exception as e:
        logger.error(f"✗ Cannot connect to Qutebrowser RL API: {e}")
        logger.error("Make sure Qutebrowser is running with: --enable-rl-api")
        logger.error(f"Expected API URL: {args.api_url}")
        return
    
    if args.mode == "train":
        logger.info("🚀 Starting training...")
        model = train_agent(
            total_timesteps=args.timesteps,
            api_url=args.api_url,
            log_dir=args.log_dir,
            model_save_path=args.model_path,
            eval_freq=args.eval_freq,
            save_freq=args.save_freq,
            verbose=args.verbose,
            **env_kwargs
        )
        logger.info("✓ Training completed!")
        
    elif args.mode == "test":
        logger.info("🧪 Starting testing...")
        test_trained_agent(
            model_path=args.model_path,
            api_url=args.api_url,
            n_episodes=args.test_episodes,
            render=True,
            **env_kwargs
        )
        logger.info("✓ Testing completed!")


if __name__ == "__main__":
    main()