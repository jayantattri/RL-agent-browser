# RL Agent Browser 🤖🌐

**Train Reinforcement Learning agents to browse the web using Qutebrowser!**

This project adds a comprehensive RL control API to [Qutebrowser](https://qutebrowser.org/), enabling AI agents to learn web navigation through keyboard-driven browsing commands.

## 🎯 What This Does

- **RL API Server**: HTTP + WebSocket server inside Qutebrowser for agent control
- **Gymnasium Environment**: `QuteEnv` for training RL agents with Stable-Baselines3
- **Web Navigation Tasks**: Agents learn to navigate, click, scroll, and interact with websites
- **Low-Memory Support**: Optimized for 8GB RAM systems

## 🚀 Quick Start

### 1. Clone and Setup

```bash
git clone https://github.com/jayantattri/RL-agent-browser.git
cd RL-agent-browser

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r rl_env/requirements.txt
```

### 2. Start Qutebrowser with RL API

```bash
# For 8GB+ systems
python3 -m qutebrowser --enable-rl-api

# For 8GB systems (optimized)
python3 -m qutebrowser --enable-rl-api --temp-basedir --nowindow
```

### 3. Train Your RL Agent

```bash
cd rl_env

# Standard training (16GB+ RAM recommended)
python3 train_qute.py --mode train

# Low-memory training (8GB RAM systems)
python3 train_qute_low_memory.py --mode check  # Check memory first
python3 train_qute_low_memory.py --mode train  # Start training
```

### 4. Test Trained Agent

```bash
# Test the agent
python3 train_qute.py --mode test
```

## 📊 8GB RAM Systems - Fully Supported! ✅

Special optimizations for resource-constrained devices:

| Component | Standard | Low-Memory | Memory Saved |
|-----------|----------|------------|--------------|
| Batch Size | 64 | 32 | 50% |
| N-Steps | 2048 | 128 | **94%** |
| Screenshots | Enabled | Disabled | 100-500MB |
| DOM Elements | 100 | 50 | 50% |

**Result**: Training works smoothly on 8GB systems with ~4-5GB available memory.

## 🔧 API Endpoints

The RL API server exposes these endpoints:

- `POST /exec` - Execute Qutebrowser commands (`{"cmd": "scroll down"}`)
- `GET /dom` - Get interactive DOM elements with bounding boxes
- `GET /state` - Current URL, title, loading status
- `GET /screenshot` - PNG screenshot of current page
- `WS /events` - Real-time navigation events

## 🎮 Example RL Tasks

- **Navigation**: Learn to use back/forward, scroll, open URLs
- **Element Interaction**: Click buttons, links, fill forms
- **Search Tasks**: Navigate to search engines, enter queries
- **Custom Goals**: Define reward functions for specific websites

## 📂 Project Structure

```
RL-agent-browser/
├── qutebrowser/browser/rl_api.py    # Core API server
├── qutebrowser/app.py               # Modified startup integration
├── rl_env/
│   ├── qute_env.py                  # Gymnasium environment
│   ├── train_qute.py                # Standard training script
│   ├── train_qute_low_memory.py     # 8GB RAM optimized training
│   ├── test_api.py                  # API testing utilities
│   ├── mock_api_server.py           # Fallback mock server
│   └── requirements.txt             # Python dependencies
├── SETUP_RL.md                      # Detailed setup guide
└── README.md                        # This file
```

## 🛠️ System Requirements

### Minimum (8GB RAM):
- Python 3.8+
- 8GB RAM (4-5GB available)
- Qt6/PyQt6
- 2GB disk space

### Recommended (16GB+ RAM):
- Python 3.9+
- 16GB+ RAM
- Qt6/PyQt6
- GPU (optional, for faster training)

## 🐛 Troubleshooting

### Qt Platform Plugin Issues (macOS)
```bash
# Fix Qt plugins path
export QT_QPA_PLATFORM_PLUGIN_PATH="/opt/homebrew/Cellar/qt/6.9.1/plugins"
export QT_PLUGIN_PATH="/opt/homebrew/Cellar/qt/6.9.1/plugins"

# Install Qt via Homebrew if needed
brew install qt6 python-pyqt6
```

### Memory Issues
```bash
# Check memory before training
python3 rl_env/train_qute_low_memory.py --mode check

# Use low-memory configuration
python3 rl_env/train_qute_low_memory.py --mode train
```

### API Connection Issues
```bash
# Test API endpoints
python3 rl_env/test_api.py

# Use mock server for testing
python3 rl_env/mock_api_server.py
```

## 🔬 Research Applications

- **Web Navigation RL**: Train agents on complex web tasks
- **UI/UX Testing**: Automated testing of web interfaces  
- **Accessibility Research**: Train assistive browsing agents
- **Human-Computer Interaction**: Study web browsing patterns

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project extends [Qutebrowser](https://qutebrowser.org/) and follows its GPL license.

## 🙏 Acknowledgments

- [Qutebrowser](https://qutebrowser.org/) - The excellent keyboard-driven browser
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) - RL algorithms
- [Gymnasium](https://gymnasium.farama.org/) - RL environment standard

---

**Ready to train your web browsing RL agent?** 🚀

```bash
git clone https://github.com/jayantattri/RL-agent-browser.git
cd RL-agent-browser
python3 -m qutebrowser --enable-rl-api
```
