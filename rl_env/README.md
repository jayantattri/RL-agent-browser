# Qutebrowser RL Environment

A complete Gymnasium environment for training reinforcement learning agents to control the Qutebrowser web browser.

## 🎯 Overview

This implementation provides:
- **Thread-safe RL API server** integrated into Qutebrowser
- **Gymnasium environment** with structured observation/action spaces
- **PPO training pipeline** with Stable-Baselines3
- **Comprehensive testing suite** for API validation
- **Example tasks** for web navigation and interaction

## 🚀 Quick Start

### 1. Install Dependencies

```bash
# From the main qutebrowser directory
.venv/bin/pip install aiohttp gymnasium stable-baselines3 numpy requests pillow torch
```

### 2. Start Qutebrowser with RL API

```bash
# Terminal 1: Start Qutebrowser with RL API
cd /path/to/qutebrowser
.venv/bin/python3 -m qutebrowser --enable-rl-api --debug --temp-basedir
```

The RL API server will start on `127.0.0.1:8888` by default.

### 3. Test the API

```bash
# Terminal 2: Test the API
cd rl_env
PYTHONPATH=.. ../.venv/bin/python3 test_api.py
```

### 4. Train an Agent

```bash
# Train for 50,000 timesteps
PYTHONPATH=.. ../.venv/bin/python3 train_qute.py --mode train --timesteps 50000
```

### 5. Test Trained Agent

```bash
# Test the trained agent
PYTHONPATH=.. ../.venv/bin/python3 train_qute.py --mode test --model-path ./models/qute_ppo
```

## 📊 Environment Details

### Observation Space

The environment uses a `gymnasium.spaces.Dict` with:

- **`url_hash`**: `Box(8,)` - SHA-256 hash of current URL (normalized to 0-1)
- **`title_hash`**: `Box(8,)` - SHA-256 hash of page title (normalized to 0-1)  
- **`loading`**: `Discrete(2)` - Whether page is loading (0/1)
- **`elements`**: `Box(max_elements, 6)` - Fixed-size array of DOM elements

Each element has 6 features:
- `x, y, width, height`: Normalized bounding box coordinates (0-1)
- `tag_type`: Numeric tag type (a=0.1, button=0.2, input=0.3, etc.)
- `has_text`: Whether element has text content (0/1)

Optional:
- **`screenshot`**: `Box(240, 320, 3)` - RGB screenshot (if enabled)

### Action Space

`Discrete(max_elements + 6)` with:

**Base Actions (0-5):**
- `0`: Scroll down
- `1`: Scroll up
- `2`: Navigate back
- `3`: Navigate forward
- `4`: Reload page
- `5`: Open start URL

**Element Actions (6+):**
- `6` to `max_elements+5`: Click DOM element by ID

### Reward Function

Default reward structure (customizable):
- `-0.01` per step (efficiency penalty)
- `+0.1` for navigation changes
- `+0.05` for element interactions
- `+1.0` for task completion
- `+10.0` for reaching target (task-specific)

## 🔧 API Endpoints

The RL API server provides:

### `POST /exec`
Execute qutebrowser command or click element:
```json
# Command execution
{"cmd": "open https://example.com"}

# Element click
{"element_id": 5}
```

### `GET /dom`
Extract interactive DOM elements:
```json
{
  "elements": [
    {
      "id": 0,
      "tag": "a",
      "text": "More information...",
      "href": "https://www.iana.org/domains/example", 
      "bounding_box": [0.1, 0.2, 0.15, 0.03]
    }
  ],
  "count": 12,
  "viewport": {"width": 1200, "height": 800}
}
```

### `GET /screenshot`
Capture screenshot as base64 PNG:
```json
{
  "success": true,
  "screenshot": "iVBORw0KGgoAAAANSUhEUgAA...",
  "format": "png",
  "encoding": "base64"
}
```

### `GET /state`
Get current page state:
```json
{
  "url": "https://example.com",
  "title": "Example Domain",
  "loading": false
}
```

### `WS /events`
WebSocket for real-time events:
```json
{"type": "load_started", "url": "https://example.com"}
{"type": "load_finished", "url": "https://example.com"}
{"type": "url_changed", "url": "https://example.com"}
```

## 🏃 Training

### Basic Training

```bash
# Train with default settings
PYTHONPATH=.. ../.venv/bin/python3 train_qute.py --mode train

# Custom training
PYTHONPATH=.. ../.venv/bin/python3 train_qute.py \
    --mode train \
    --timesteps 100000 \
    --max-steps 50 \
    --max-elements 30 \
    --save-freq 10000
```

### Training Options

- `--timesteps`: Total training timesteps (default: 50000)
- `--max-steps`: Max steps per episode (default: 50)
- `--max-elements`: Max DOM elements to track (default: 50)
- `--include-screenshot`: Include screenshots in observations
- `--eval-freq`: Evaluation frequency (default: 5000)
- `--save-freq`: Model save frequency (default: 10000)

### Model Files

Training creates:
- `./models/qute_ppo.zip`: Final trained model
- `./models/qute_ppo_checkpoint_N_steps.zip`: Periodic checkpoints
- `./models/best_model.zip`: Best model from evaluation
- `./logs/`: Tensorboard logs

## 🧪 Testing

### API Testing

```bash
# Full test suite
PYTHONPATH=.. ../.venv/bin/python3 test_api.py

# Test specific API URL
PYTHONPATH=.. ../.venv/bin/python3 test_api.py --api-url http://127.0.0.1:8899

# Verbose testing
PYTHONPATH=.. ../.venv/bin/python3 test_api.py --verbose
```

### Agent Testing

```bash
# Test trained agent
PYTHONPATH=.. ../.venv/bin/python3 train_qute.py \
    --mode test \
    --model-path ./models/qute_ppo \
    --test-episodes 10
```

## 🎮 Custom Tasks

### Simple Navigation Task

```python
from qute_env import SimpleNavigationEnv

# Task: Click "More information" link on example.com
env = SimpleNavigationEnv(
    start_url="https://example.com",
    max_steps=20
)
```

### Custom Task Implementation

```python
from qute_env import QuteEnv

class FormFillingEnv(QuteEnv):
    def __init__(self, **kwargs):
        kwargs.setdefault('start_url', 'https://httpbin.org/forms/post')
        super().__init__(**kwargs)
    
    def _check_task_completion(self, url: str) -> bool:
        return 'success' in url.lower()
    
    def _calculate_reward(self, obs, action, info) -> float:
        reward = super()._calculate_reward(obs, action, info)
        
        # Custom rewards for form interaction
        if action >= len(self.base_actions):
            reward += 0.2  # Reward element interactions
            
        return reward
```

## 🔧 Configuration

### Environment Parameters

```python
env = QuteEnv(
    api_url="http://127.0.0.1:8888",   # API server URL
    include_screenshot=False,          # Include screenshots
    max_elements=50,                   # Max DOM elements
    timeout=10.0,                      # Request timeout
    start_url="https://example.com",   # Starting URL
    max_steps=100                      # Max episode steps
)
```

### CLI Flags for Qutebrowser

```bash
# Basic RL API
--enable-rl-api

# Custom port
--enable-rl-api --rl-api-port 9000

# Debug mode
--enable-rl-api --debug --temp-basedir

# Headless mode (for servers)
--enable-rl-api --nowindow
```

## 🐛 Troubleshooting

### Common Issues

**API Connection Failed**
```bash
# Check if Qutebrowser is running with API
curl http://127.0.0.1:8888/state

# Check logs
.venv/bin/python3 -m qutebrowser --enable-rl-api --debug
```

**Qt Platform Plugin Error**
```bash
# On headless systems
export QT_QPA_PLATFORM=offscreen
# or
xvfb-run -a python3 -m qutebrowser --enable-rl-api --nowindow
```

**Import Errors**
```bash
# Check Python path
PYTHONPATH=.. python3 -c "from qute_env import QuteEnv"

# Install missing dependencies
pip install gymnasium stable-baselines3 pillow
```

**Element Click Failures**
- Elements are numbered dynamically based on DOM order
- Use consistent starting URLs for reproducible element IDs
- Check browser console for JavaScript errors
- Some sites may block JavaScript injection

**Training Issues**
- Start with small `max_elements` (20-30) for faster training
- Use shorter episodes (`max_steps=30`) initially
- Disable screenshots for faster training
- Check tensorboard logs for training progress

### Performance Optimization

**For Training:**
```python
env = QuteEnv(
    include_screenshot=False,  # Disable screenshots
    max_elements=20,          # Fewer elements
    max_steps=30,             # Shorter episodes
    timeout=5.0               # Faster timeouts
)
```

**For Evaluation:**
```python
env = QuteEnv(
    include_screenshot=True,   # Enable for visual feedback
    max_elements=50,          # More elements for complexity
    max_steps=100,            # Longer episodes
    timeout=10.0              # More patience
)
```

## 📈 Monitoring

### Tensorboard

```bash
# View training progress
tensorboard --logdir ./logs

# Open browser to http://localhost:6006
```

Key metrics:
- `rollout/ep_rew_mean_10`: Average reward (last 10 episodes)
- `rollout/success_rate`: Task completion rate
- `rollout/navigation_successes`: Successful navigations
- `train/policy_loss`: PPO policy loss
- `train/value_loss`: Value function loss

### Manual Monitoring

```python
# Monitor environment state
import requests

# Get current state
state = requests.get("http://127.0.0.1:8888/state").json()
print(f"URL: {state['url']}")

# Get DOM elements
dom = requests.get("http://127.0.0.1:8888/dom").json()
print(f"Elements: {len(dom['elements'])}")
```

## 🔒 Security Notes

- API server only binds to `127.0.0.1` (localhost)
- No authentication required (safe for localhost)
- Never expose API to external networks
- Use `--temp-basedir` for isolated testing
- Browser runs with normal user permissions

## 📚 Examples

### Example 1: Manual Control

```python
import requests

api_url = "http://127.0.0.1:8888"

# Navigate to page
requests.post(f"{api_url}/exec", json={"cmd": "open https://example.com"})

# Get elements
dom = requests.get(f"{api_url}/dom").json()
print(f"Found {len(dom['elements'])} elements")

# Click first link
if dom['elements']:
    link_id = dom['elements'][0]['id']
    result = requests.post(f"{api_url}/exec", json={"element_id": link_id})
    print(f"Click result: {result.json()}")
```

### Example 2: Environment Usage

```python
from qute_env import make_simple_task_env

env = make_simple_task_env()
obs, info = env.reset()

for step in range(10):
    action = env.action_space.sample()
    obs, reward, done, truncated, info = env.step(action)
    print(f"Step {step}: reward={reward:.3f}")
    
    if done:
        break

env.close()
```

### Example 3: PPO Training

```python
from stable_baselines3 import PPO
from qute_env import make_simple_task_env

env = make_simple_task_env()
model = PPO("MultiInputPolicy", env, verbose=1)
model.learn(total_timesteps=10000)
model.save("my_qute_agent")

# Test the agent
obs, info = env.reset()
for _ in range(20):
    action, _states = model.predict(obs)
    obs, reward, done, truncated, info = env.step(action)
    if done:
        break
```

## 🤝 Contributing

To extend the RL environment:

1. **New Actions**: Add to `base_actions` list and implement in `_action_to_command()`
2. **New Observations**: Extend observation space in `__init__()`
3. **New Tasks**: Create subclass of `QuteEnv` with custom reward/completion logic
4. **New API Endpoints**: Add to `rl_api.py` server

## 📄 License

Same as Qutebrowser (GPL-3.0-or-later)