#!/usr/bin/env python3
"""Demo script showing how to use the Qutebrowser RL environment.

This script demonstrates the complete workflow:
1. Starting Qutebrowser with RL API
2. Testing the API endpoints
3. Using the Gymnasium environment
4. Training a simple agent
"""

import sys
import time
import subprocess
import signal
import requests
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))


def start_qutebrowser():
    """Start Qutebrowser with RL API in the background."""
    print("🚀 Starting Qutebrowser with RL API...")
    
    # Command to start qutebrowser
    cmd = [
        sys.executable, "-m", "qutebrowser",
        "--enable-rl-api",
        "--rl-api-port", "8888",
        "--debug",
        "--temp-basedir",
        "--nowindow"  # Try without window for demo
    ]
    
    try:
        # Start qutebrowser process
        process = subprocess.Popen(
            cmd,
            cwd=Path(__file__).parent.parent,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={"PYTHONPATH": str(Path(__file__).parent.parent)}
        )
        
        print(f"   Process started with PID: {process.pid}")
        
        # Wait a few seconds for startup
        print("   Waiting for startup...")
        time.sleep(5)
        
        # Check if process is still running
        if process.poll() is not None:
            stdout, stderr = process.communicate()
            print(f"   ❌ Process exited early with code {process.returncode}")
            print("   STDOUT:", stdout.decode())
            print("   STDERR:", stderr.decode())
            return None
            
        return process
        
    except Exception as e:
        print(f"   ❌ Failed to start Qutebrowser: {e}")
        return None


def test_api():
    """Test the RL API endpoints."""
    print("\n🧪 Testing RL API endpoints...")
    
    api_url = "http://localhost:8888"
    
    # Test connection
    try:
        response = requests.get(f"{api_url}/state", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print(f"   ✅ API connection successful")
            print(f"   URL: {data.get('url', 'unknown')}")
            print(f"   Title: {data.get('title', 'unknown')}")
        else:
            print(f"   ❌ API returned status {response.status_code}")
            return False
    except Exception as e:
        print(f"   ❌ API connection failed: {e}")
        return False
    
    # Test command execution
    try:
        response = requests.post(
            f"{api_url}/exec",
            json={"cmd": "open https://example.com"},
            timeout=10
        )
        if response.status_code == 200:
            data = response.json()
            if data.get('success'):
                print("   ✅ Command execution successful")
            else:
                print(f"   ❌ Command failed: {data.get('error')}")
        else:
            print(f"   ❌ Command request failed: {response.status_code}")
    except Exception as e:
        print(f"   ❌ Command execution failed: {e}")
    
    # Test DOM extraction
    try:
        time.sleep(2)  # Wait for page load
        response = requests.get(f"{api_url}/dom", timeout=10)
        if response.status_code == 200:
            data = response.json()
            elements = data.get('elements', [])
            print(f"   ✅ DOM extraction successful - {len(elements)} elements")
        else:
            print(f"   ❌ DOM extraction failed: {response.status_code}")
    except Exception as e:
        print(f"   ❌ DOM extraction failed: {e}")
        
    return True


def test_environment():
    """Test the Gymnasium environment."""
    print("\n🏋️ Testing Gymnasium environment...")
    
    try:
        from qute_env import make_simple_task_env
        
        # Create environment
        env = make_simple_task_env(api_url="http://localhost:8888")
        print("   ✅ Environment created")
        
        # Test reset
        obs, info = env.reset()
        print("   ✅ Environment reset successful")
        print(f"   Initial URL: {obs.get('url', 'unknown')}")
        print(f"   Elements found: {len(obs.get('elements', []))}")
        
        # Test a few steps
        for i in range(3):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, step_info = env.step(action)
            print(f"   Step {i+1}: action={action}, reward={reward:.3f}")
            
            if terminated or truncated:
                print("   Episode terminated")
                break
                
        env.close()
        print("   ✅ Environment test completed")
        return True
        
    except Exception as e:
        print(f"   ❌ Environment test failed: {e}")
        return False


def demo_training():
    """Demonstrate training setup."""
    print("\n🤖 Training demo...")
    
    try:
        from stable_baselines3 import PPO
        from qute_env import make_simple_task_env
        
        # Create environment
        env = make_simple_task_env(api_url="http://localhost:8888")
        
        # Create PPO model
        model = PPO("MultiInputPolicy", env, verbose=1)
        print("   ✅ PPO model created")
        
        # Train for a few steps (demo only)
        print("   🏃 Running short training demo...")
        model.learn(total_timesteps=100)  # Very short for demo
        
        print("   ✅ Training demo completed")
        
        # Test the trained model
        print("   🎯 Testing trained model...")
        obs, info = env.reset()
        for i in range(3):
            action, _states = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            print(f"   Predicted action {i+1}: {action}, reward: {reward:.3f}")
            
            if terminated or truncated:
                break
                
        env.close()
        return True
        
    except Exception as e:
        print(f"   ❌ Training demo failed: {e}")
        return False


def main():
    """Run the complete demo."""
    print("=" * 60)
    print("🎮 Qutebrowser RL Environment Demo")
    print("=" * 60)
    
    qute_process = None
    
    try:
        # Start Qutebrowser
        qute_process = start_qutebrowser()
        if qute_process is None:
            print("\n❌ Cannot proceed without Qutebrowser. Exiting.")
            return
        
        # Wait for API to be ready
        print("\n⏳ Waiting for API to be ready...")
        api_ready = False
        for attempt in range(10):
            try:
                response = requests.get("http://localhost:8888/state", timeout=2)
                if response.status_code == 200:
                    api_ready = True
                    break
            except:
                pass
            time.sleep(1)
            print(f"   Attempt {attempt + 1}/10...")
        
        if not api_ready:
            print("\n❌ API not ready after 10 seconds. Exiting.")
            return
        
        print("   ✅ API is ready!")
        
        # Run tests
        success = True
        success &= test_api()
        success &= test_environment() 
        success &= demo_training()
        
        # Summary
        print("\n" + "=" * 60)
        if success:
            print("🎉 Demo completed successfully!")
            print("\nNext steps:")
            print("1. Start Qutebrowser: python -m qutebrowser --enable-rl-api")
            print("2. Run training: cd rl_env && python train_qute.py --mode train")
            print("3. Test agent: python train_qute.py --mode test")
        else:
            print("⚠️  Demo completed with some issues")
            print("Check the output above for error details")
        print("=" * 60)
        
    except KeyboardInterrupt:
        print("\n\n🛑 Demo interrupted by user")
        
    finally:
        # Clean up
        if qute_process:
            print("\n🧹 Cleaning up...")
            try:
                qute_process.terminate()
                qute_process.wait(timeout=5)
                print("   ✅ Qutebrowser process terminated")
            except subprocess.TimeoutExpired:
                qute_process.kill()
                print("   ⚠️  Qutebrowser process killed (timeout)")
            except Exception as e:
                print(f"   ⚠️  Error during cleanup: {e}")


if __name__ == "__main__":
    main()
