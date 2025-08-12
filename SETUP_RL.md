# Qutebrowser RL Integration - Complete Setup Guide

This document provides complete setup instructions for the Qutebrowser reinforcement learning integration, allowing external Python processes to control Qutebrowser programmatically via an HTTP/WebSocket API.

## 🎯 What Was Implemented

### Core RL API Server (`qutebrowser/browser/rl_api.py`)
- **Thread-safe HTTP/WebSocket server** using aiohttp
- **Complete API endpoints** with proper Qt integration:
  - `POST /exec` - Execute commands or click elements by ID
  - `GET /dom` - Extract interactive DOM elements with normalized coordinates
  - `GET /screenshot` - Capture screenshots as base64 PNG
  - `GET /state` - Get current page state (URL, title, loading status)
  - `WS /events` - Real-time navigation events stream
- **Security-first design** - binds only to 127.0.0.1
- **Robust error handling** and logging
- **Clean shutdown** integration with Qutebrowser lifecycle

### CLI Integration (`qutebrowser/qutebrowser.py` & `qutebrowser/app.py`)
- **New CLI flags**:
  - `--enable-rl-api` - Enable the RL API server
  - `--rl-api-port` - Configure port (default: 8888)
- **Thread-safe startup** - API runs in separate thread
- **Graceful shutdown** - Proper cleanup on Qutebrowser exit

### Gymnasium Environment (`rl_env/qute_env.py`)
- **Complete Gym.Env implementation** with structured spaces:
  - **Observation space**: Dict with url_hash, title_hash, loading state, DOM elements array
  - **Action space**: Discrete actions for navigation + element clicks
  - **Configurable rewards** with task-specific completion detection
- **Robust API communication** with timeout handling
- **Element interaction** via normalized coordinates
- **Screenshot support** (optional for visual observations)
- **Custom task implementations** (SimpleNavigationEnv example)

### Training Pipeline (`rl_env/train_qute.py`)
- **PPO integration** with Stable-Baselines3
- **MultiInputPolicy** for dict observation spaces
- **Comprehensive callbacks** for monitoring and checkpointing
- **Train/test modes** with model save/load
- **Custom metrics tracking** (success rate, navigation events)
- **Tensorboard logging** for training visualization

### Testing Suite (`rl_env/test_api.py`)
- **Complete API validation** - tests all endpoints
- **Environment integration testing** 
- **Error detection and troubleshooting guidance**
- **Screenshot capture verification**
- **WebSocket event testing**

### Documentation (`rl_env/README.md`)
- **Complete setup instructions** 
- **API endpoint reference**
- **Training pipeline documentation**
- **Troubleshooting guide**
- **Custom task implementation examples**

## 🚀 Quick Start

### 1. Install Dependencies
```bash
# Navigate to qutebrowser directory
cd /path/to/qutebrowser

# Install RL dependencies
.venv/bin/pip install aiohttp gymnasium stable-baselines3 numpy requests pillow torch
```

### 2. Start Qutebrowser with RL API
```bash
# Terminal 1: Start Qutebrowser with RL API enabled
.venv/bin/python3 -m qutebrowser --enable-rl-api --debug --temp-basedir

# The API server will start on 127.0.0.1:8888
# Look for log message: "RL API server starting on 127.0.0.1:8888"
```

### 3. Test the API
```bash
# Terminal 2: Run comprehensive API tests
cd rl_env
PYTHONPATH=.. ../.venv/bin/python3 test_api.py

# Expected output: All tests should pass
# This validates API connectivity and functionality
```

### 4. Train an Agent
```bash
# Train a simple navigation agent
PYTHONPATH=.. ../.venv/bin/python3 train_qute.py \
    --mode train \
    --timesteps 50000 \
    --max-steps 30

# Training progress will be saved to ./logs (viewable with tensorboard)
# Model checkpoints saved to ./models/
```

### 5. Test Trained Agent
```bash
# Test the trained agent
PYTHONPATH=.. ../.venv/bin/python3 train_qute.py \
    --mode test \
    --model-path ./models/qute_ppo \
    --test-episodes 5

# Watch the agent control the browser automatically
```

## 📊 Technical Architecture

### Thread-Safe Qt Integration
The RL API uses proper Qt thread safety mechanisms:
- **QTimer.singleShot()** for main thread execution
- **asyncio.Future** for async/await integration  
- **Thread-isolated server** running in daemon thread
- **Clean shutdown** via Qt signal connections

### Observation Space Design
```python
observation_space = spaces.Dict({
    'url_hash': spaces.Box(low=0, high=1, shape=(8,), dtype=np.float32),
    'title_hash': spaces.Box(low=0, high=1, shape=(8,), dtype=np.float32), 
    'loading': spaces.Discrete(2),
    'elements': spaces.Box(low=0.0, high=1.0, shape=(max_elements, 6), dtype=np.float32),
    # Optional: 'screenshot': spaces.Box(low=0, high=255, shape=(240, 320, 3), dtype=np.uint8)
})
```

### Action Space Design
```python
# Discrete actions: navigation (0-5) + element clicks (6+)
action_space = spaces.Discrete(max_elements + 6)

# Base actions:
# 0: scroll_down, 1: scroll_up, 2: nav_back, 3: nav_forward, 4: reload_page, 5: open_start_url
# 6+: click_element_0, click_element_1, ..., click_element_N
```

### API Endpoint Specifications

#### POST /exec
```json
// Command execution
{"cmd": "open https://example.com"}

// Element click  
{"element_id": 5}

// Response
{"success": true, "message": "Command executed", "command": "open https://example.com"}
```

#### GET /dom  
```json
{
  "elements": [
    {
      "id": 0,
      "tag": "a", 
      "text": "More information...",
      "href": "https://www.iana.org/domains/example",
      "bounding_box": [0.1, 0.2, 0.15, 0.03]  // normalized [x, y, width, height]
    }
  ],
  "count": 12,
  "viewport": {"width": 1200, "height": 800}
}
```

#### GET /screenshot
```json
{
  "success": true,
  "screenshot": "iVBORw0KGgoAAAANSUhEUgAA...",  // base64 PNG
  "format": "png",
  "encoding": "base64"
}
```

#### GET /state
```json
{
  "url": "https://example.com",
  "title": "Example Domain", 
  "loading": false
}
```

#### WS /events
```json
{"type": "load_started", "url": "https://example.com"}
{"type": "load_finished", "url": "https://example.com"}  
{"type": "url_changed", "url": "https://example.com"}
```

## 🔧 Configuration Options

### Environment Parameters
```python
env = QuteEnv(
    api_url="http://127.0.0.1:8888",    # API server URL
    include_screenshot=False,           # Include screenshots in observations
    max_elements=50,                    # Maximum DOM elements to track
    timeout=10.0,                       # Request timeout seconds
    start_url="https://example.com",    # Episode start URL
    max_steps=100                       # Maximum steps per episode
)
```

### CLI Options
```bash
# Basic API
--enable-rl-api

# Custom port
--enable-rl-api --rl-api-port 9000

# Debug mode with temporary profile
--enable-rl-api --debug --temp-basedir

# Headless mode (for servers)  
--enable-rl-api --nowindow
```

### Training Parameters
```bash
python train_qute.py \
    --mode train \
    --timesteps 100000 \        # Total training steps
    --max-steps 50 \            # Max episode length
    --max-elements 30 \         # DOM elements to track
    --eval-freq 5000 \          # Evaluation frequency  
    --save-freq 10000 \         # Model save frequency
    --include-screenshot        # Include visual observations
```

## 🧪 Testing & Validation

### Manual API Testing
```bash
# Test basic connectivity
curl http://127.0.0.1:8888/state

# Execute command
curl -X POST http://127.0.0.1:8888/exec \
     -H "Content-Type: application/json" \
     -d '{"cmd": "open https://example.com"}'

# Get DOM elements
curl http://127.0.0.1:8888/dom
```

### Automated Test Suite
```bash
# Run complete test suite
cd rl_env
PYTHONPATH=.. ../.venv/bin/python3 test_api.py

# Test with custom API URL
PYTHONPATH=.. ../.venv/bin/python3 test_api.py --api-url http://127.0.0.1:9000

# Verbose testing with detailed output
PYTHONPATH=.. ../.venv/bin/python3 test_api.py --verbose
```

### Environment Testing
```python
# Test environment directly
from rl_env.qute_env import make_simple_task_env

env = make_simple_task_env()
obs, info = env.reset()
print("Observation shapes:", {k: v.shape if hasattr(v, 'shape') else type(v) for k, v in obs.items()})

# Take random actions
for i in range(10):
    action = env.action_space.sample()
    obs, reward, done, truncated, info = env.step(action)
    print(f"Step {i}: action={action}, reward={reward:.3f}")
    if done:
        break
```

## 🐛 Troubleshooting

### Common Issues & Solutions

**"Cannot connect to Qutebrowser RL API"**
```bash
# Check if Qutebrowser is running with API
curl http://127.0.0.1:8888/state

# Check Qutebrowser logs for API startup
.venv/bin/python3 -m qutebrowser --enable-rl-api --debug | grep "RL API"

# Try different port
.venv/bin/python3 -m qutebrowser --enable-rl-api --rl-api-port 9000
```

**Qt Platform Plugin Errors**
```bash
# For headless servers
export QT_QPA_PLATFORM=offscreen
.venv/bin/python3 -m qutebrowser --enable-rl-api --nowindow

# With Xvfb
xvfb-run -a .venv/bin/python3 -m qutebrowser --enable-rl-api

# On macOS
export QT_QPA_PLATFORM_PLUGIN_PATH=/path/to/qt/plugins
```

**Import Errors**
```bash
# Check Python path setup
cd rl_env
PYTHONPATH=.. python3 -c "from qute_env import QuteEnv; print('Success')"

# Install missing dependencies
pip install gymnasium stable-baselines3 aiohttp pillow requests
```

**Element Click Failures**
- Elements are dynamically numbered - use consistent start URLs
- Some sites block JavaScript injection
- Check browser console for JS errors
- Verify element visibility in viewport

**Training Issues**
- Start with small max_elements (20-30) for speed
- Use shorter episodes initially (max_steps=30)
- Disable screenshots for faster training
- Monitor tensorboard logs: `tensorboard --logdir ./logs`

### Performance Optimization

**For Fast Training:**
```python
env = QuteEnv(
    include_screenshot=False,  # Faster without images
    max_elements=20,          # Fewer elements
    max_steps=30,             # Shorter episodes
    timeout=5.0               # Quicker timeouts
)
```

**For Rich Observations:**
```python
env = QuteEnv(
    include_screenshot=True,   # Visual feedback
    max_elements=100,         # More interaction options
    max_steps=200,            # Longer episodes
    timeout=15.0              # Patient requests
)
```

## 🔒 Security Considerations

- **Localhost-only binding** - API never exposed externally
- **No authentication** - safe for localhost development
- **Sandboxed browser** - use `--temp-basedir` for isolation
- **Standard permissions** - no elevated privileges required
- **Clean shutdown** - no resource leaks

## 📈 Monitoring & Metrics

### Tensorboard Metrics
```bash
# Start tensorboard
tensorboard --logdir ./logs

# Key metrics to monitor:
# - rollout/ep_rew_mean_10: Recent episode rewards
# - rollout/success_rate: Task completion rate  
# - rollout/navigation_successes: Successful navigations
# - train/policy_loss: PPO policy optimization
# - train/value_loss: Value function learning
```

### Real-time Monitoring
```python
import requests

# Monitor current state
def check_status():
    state = requests.get("http://127.0.0.1:8888/state").json()
    dom = requests.get("http://127.0.0.1:8888/dom").json()
    print(f"URL: {state['url']}")
    print(f"Elements: {len(dom['elements'])}")
    print(f"Loading: {state['loading']}")

check_status()
```

## 📚 Extension Examples

### Custom Task Implementation
```python
from rl_env.qute_env import QuteEnv

class FormFillingEnv(QuteEnv):
    """Custom task: Fill out a web form."""
    
    def __init__(self, **kwargs):
        kwargs.setdefault('start_url', 'https://httpbin.org/forms/post')
        kwargs.setdefault('max_steps', 50)
        super().__init__(**kwargs)
        
    def _check_task_completion(self, url: str) -> bool:
        return 'success' in url.lower()
        
    def _calculate_reward(self, obs, action, info) -> float:
        reward = super()._calculate_reward(obs, action, info)
        
        # Bonus for form interactions
        if action >= len(self.base_actions):
            reward += 0.5  # Encourage element clicks
            
        # Big reward for form submission
        current_url = obs.get('current_url', '')
        if 'success' in current_url:
            reward += 20.0
            
        return reward
```

### Custom Training Loop
```python
from stable_baselines3 import PPO
from rl_env.qute_env import QuteEnv

# Create custom environment
env = QuteEnv(
    start_url="https://my-webapp.com",
    max_steps=100,
    include_screenshot=True
)

# Train with custom hyperparameters
model = PPO(
    "MultiInputPolicy",
    env,
    learning_rate=1e-4,
    n_steps=4096,
    batch_size=128,
    verbose=1
)

# Train with periodic evaluation
model.learn(total_timesteps=200000)
model.save("my_custom_agent")

# Test the agent
obs, info = env.reset()
for step in range(100):
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, done, truncated, info = env.step(action)
    print(f"Step {step}: {info.get('command', 'click')}, reward: {reward:.3f}")
    if done:
        print("Task completed!")
        break
```

## ✅ Verification Checklist

- [ ] Qutebrowser starts with `--enable-rl-api` flag
- [ ] API server responds at http://127.0.0.1:8888/state  
- [ ] All API endpoints return valid JSON
- [ ] DOM extraction returns interactive elements
- [ ] Screenshot capture works (base64 PNG)
- [ ] Element clicking triggers navigation
- [ ] WebSocket events stream properly
- [ ] Environment imports without errors
- [ ] Training script runs without crashes
- [ ] Model saves and loads correctly
- [ ] Test suite passes all checks

## 🎉 Success!

You now have a complete reinforcement learning integration for Qutebrowser! The implementation provides:

- **Production-ready API server** with thread-safe Qt integration
- **Standardized Gym environment** compatible with all RL libraries  
- **Complete training pipeline** with PPO and monitoring
- **Comprehensive testing** and validation tools
- **Rich documentation** and troubleshooting guides

The RL agent can now learn to:
- Navigate web pages using Qutebrowser's command system
- Click links and buttons by observing DOM structure
- Fill forms and interact with web applications
- Complete complex multi-step web tasks

Ready for research, automation, and web task learning!