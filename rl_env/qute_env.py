"""Gymnasium environment for controlling Qutebrowser via RL API.

This module provides a Gym environment that interfaces with Qutebrowser's
RL API to enable reinforcement learning agents to control the browser.
"""

import time
import json
import logging
import hashlib
import base64
import numpy as np
from typing import Dict, List, Any, Tuple, Optional, Union
import gymnasium as gym
from gymnasium import spaces
import requests


class QuteEnv(gym.Env):
    """Gymnasium environment for Qutebrowser RL control.
    
    This environment allows RL agents to interact with Qutebrowser by:
    - Executing commands via the /exec endpoint
    - Observing the DOM structure via /dom endpoint
    - Getting page state via /state endpoint
    - Optionally receiving screenshots
    """
    
    def __init__(
        self,
        api_url: str = "http://127.0.0.1:8888",
        include_screenshot: bool = False,
        max_elements: int = 100,
        timeout: float = 10.0,
        start_url: str = "https://example.com",
        max_steps: int = 100
    ):
        """Initialize the Qutebrowser environment.
        
        Args:
            api_url: Base URL for the Qutebrowser RL API
            include_screenshot: Whether to include screenshots in observations
            max_elements: Maximum number of DOM elements (fixed-size array)
            timeout: Request timeout in seconds
            start_url: URL to navigate to on reset
            max_steps: Maximum steps per episode
        """
        super().__init__()
        
        self.api_url = api_url.rstrip('/')
        self.include_screenshot = include_screenshot
        self.max_elements = max_elements
        self.timeout = timeout
        self.start_url = start_url
        self.max_steps = max_steps
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        
        # Define action space - discrete actions
        # 0-5: Base navigation actions
        # 6+: Click element actions (max_elements possible clicks)
        self.base_actions = [
            "scroll_down",
            "scroll_up", 
            "nav_back",
            "nav_forward",
            "reload_page",
            "open_start_url"
        ]
        
        self.total_actions = len(self.base_actions) + max_elements
        self.action_space = spaces.Discrete(self.total_actions)
        
        # Define observation space using Dict with fixed-size arrays
        obs_spaces = {
            # URL as hash (to make it numeric)
            'url_hash': spaces.Box(low=0, high=1, shape=(8,), dtype=np.float32),
            # Title as hash
            'title_hash': spaces.Box(low=0, high=1, shape=(8,), dtype=np.float32),
            # Loading state
            'loading': spaces.Discrete(2),
            # Elements as fixed-size array: max_elements × 6 features
            # Features: [x, y, width, height, tag_type, has_text]
            'elements': spaces.Box(
                low=0.0, high=1.0, 
                shape=(max_elements, 6), 
                dtype=np.float32
            ),
        }
        
        if include_screenshot:
            # Screenshot as RGB image (resized to reasonable size)
            obs_spaces['screenshot'] = spaces.Box(
                low=0, high=255, 
                shape=(240, 320, 3),  # Small screenshot for efficiency
                dtype=np.uint8
            )
            
        self.observation_space = spaces.Dict(obs_spaces)
        
        # Tag type mapping for numerical representation
        self.tag_types = {
            'a': 0.1, 'button': 0.2, 'input': 0.3, 'textarea': 0.4,
            'select': 0.5, 'div': 0.6, 'span': 0.7, 'other': 0.8
        }
        
        # Environment state
        self.current_obs = None
        self.step_count = 0
        self.episode_reward = 0.0
        self.last_url = ""
        
        # Check if API is available
        self._check_api_connection()
        
    def _check_api_connection(self) -> None:
        """Check if the Qutebrowser RL API is available."""
        try:
            response = requests.get(f"{self.api_url}/state", timeout=5.0)
            if response.status_code == 200:
                self.logger.info("Successfully connected to Qutebrowser RL API")
            else:
                self.logger.warning(f"API responded with status {response.status_code}")
        except requests.exceptions.RequestException as e:
            self.logger.error(f"Failed to connect to Qutebrowser RL API: {e}")
            raise ConnectionError(
                f"Cannot connect to Qutebrowser RL API at {self.api_url}. "
                "Make sure Qutebrowser is running with --enable-rl-api flag."
            )
            
    def _hash_string(self, text: str) -> np.ndarray:
        """Convert string to fixed-size numeric hash."""
        # Use SHA-256 hash and take first 8 bytes, normalize to 0-1
        hash_bytes = hashlib.sha256(text.encode()).digest()[:8]
        return np.array([b / 255.0 for b in hash_bytes], dtype=np.float32)
        
    def _execute_command(self, command: str) -> Dict[str, Any]:
        """Execute a command via the API."""
        try:
            response = requests.post(
                f"{self.api_url}/exec",
                json={"cmd": command},
                timeout=self.timeout
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            self.logger.error(f"Failed to execute command '{command}': {e}")
            return {"success": False, "error": str(e)}
            
    def _click_element(self, element_id: int) -> Dict[str, Any]:
        """Click element by ID via the API."""
        try:
            response = requests.post(
                f"{self.api_url}/exec",
                json={"element_id": int(element_id)},  # Convert numpy int64 to Python int
                timeout=self.timeout
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            self.logger.error(f"Failed to click element {element_id}: {e}")
            return {"success": False, "error": str(e)}
            
    def _wait_for_page_load(self, max_wait: float = 3.0) -> None:
        """Wait for page to finish loading."""
        start_time = time.time()
        while time.time() - start_time < max_wait:
            try:
                response = requests.get(f"{self.api_url}/state", timeout=2.0)
                if response.status_code == 200:
                    state = response.json()
                    if not state.get('loading', False):
                        return
            except requests.exceptions.RequestException:
                pass
            time.sleep(0.1)
            
    def _get_observation(self) -> Dict[str, Any]:
        """Get current observation from the browser."""
        obs = {}
        
        # Get page state
        try:
            state_response = requests.get(f"{self.api_url}/state", timeout=self.timeout)
            state_response.raise_for_status()
            state_data = state_response.json()
            
            url = state_data.get('url', '')
            title = state_data.get('title', '')
            loading = state_data.get('loading', False)
            
            obs['url_hash'] = self._hash_string(url)
            obs['title_hash'] = self._hash_string(title)
            obs['loading'] = 1 if loading else 0
            
        except requests.exceptions.RequestException as e:
            self.logger.error(f"Failed to get page state: {e}")
            obs['url_hash'] = self._hash_string('')
            obs['title_hash'] = self._hash_string('')
            obs['loading'] = 0
            
        # Get DOM elements
        try:
            dom_response = requests.get(f"{self.api_url}/dom", timeout=self.timeout)
            dom_response.raise_for_status()
            dom_data = dom_response.json()
            
            elements = dom_data.get('elements', [])
            
            # Convert to fixed-size array
            element_array = np.zeros((self.max_elements, 6), dtype=np.float32)
            
            for i, elem in enumerate(elements[:self.max_elements]):
                bbox = elem.get('bounding_box', [0, 0, 0, 0])
                tag = elem.get('tag', 'other')
                text = elem.get('text', '')
                
                # Features: [x, y, width, height, tag_type, has_text]
                element_array[i] = [
                    float(bbox[0]) if len(bbox) > 0 else 0.0,  # x (normalized)
                    float(bbox[1]) if len(bbox) > 1 else 0.0,  # y (normalized)
                    float(bbox[2]) if len(bbox) > 2 else 0.0,  # width (normalized)
                    float(bbox[3]) if len(bbox) > 3 else 0.0,  # height (normalized)
                    self.tag_types.get(tag, 0.8),              # tag type
                    1.0 if text.strip() else 0.0               # has text
                ]
                
            obs['elements'] = element_array
            
        except requests.exceptions.RequestException as e:
            self.logger.error(f"Failed to get DOM: {e}")
            obs['elements'] = np.zeros((self.max_elements, 6), dtype=np.float32)
            
        # Get screenshot if requested
        if self.include_screenshot:
            try:
                screenshot_response = requests.get(
                    f"{self.api_url}/screenshot", 
                    timeout=self.timeout
                )
                screenshot_response.raise_for_status()
                screenshot_data = screenshot_response.json()
                
                if screenshot_data.get('success'):
                    # Decode base64 image and resize
                    import PIL.Image
                    import io
                    
                    image_data = base64.b64decode(screenshot_data['screenshot'])
                    image = PIL.Image.open(io.BytesIO(image_data))
                    image = image.resize((320, 240))
                    obs['screenshot'] = np.array(image, dtype=np.uint8)
                else:
                    obs['screenshot'] = np.zeros((240, 320, 3), dtype=np.uint8)
                
            except Exception as e:
                self.logger.error(f"Failed to get screenshot: {e}")
                obs['screenshot'] = np.zeros((240, 320, 3), dtype=np.uint8)
                
        return obs
        
    def _action_to_command(self, action: int) -> Tuple[str, Optional[int]]:
        """Convert discrete action to command or element click.
        
        Returns:
            Tuple of (command_string, element_id)
        """
        if action < len(self.base_actions):
            # Base actions
            action_name = self.base_actions[action]
            
            if action_name == "scroll_down":
                return "scroll down", None
            elif action_name == "scroll_up":
                return "scroll up", None
            elif action_name == "nav_back":
                return "back", None
            elif action_name == "nav_forward":
                return "forward", None
            elif action_name == "reload_page":
                return "reload", None
            elif action_name == "open_start_url":
                return f"open {self.start_url}", None
                
        else:
            # Element click actions
            element_id = action - len(self.base_actions)
            return "", element_id
            
        return "nop", None  # No operation
        
    def _calculate_reward(self, obs: Dict[str, Any], action: int, info: Dict[str, Any]) -> float:
        """Calculate reward for the current step.
        
        This is a configurable reward function that can be overridden.
        """
        reward = 0.0
        
        # Small negative reward for each step to encourage efficiency
        reward -= 0.01
        
        # Get current URL from state for reward calculation
        try:
            state_response = requests.get(f"{self.api_url}/state", timeout=2.0)
            if state_response.status_code == 200:
                state_data = state_response.json()
                current_url = state_data.get('url', '')
                
                # Reward for navigation progress
                if current_url != self.last_url:
                    reward += 0.1  # Small reward for navigation
                    self.last_url = current_url
                    
                # Task-specific rewards (can be customized)
                if self._check_task_completion(current_url):
                    reward += 1.0
                    
        except requests.exceptions.RequestException:
            pass
        
        # Small positive reward for element interactions
        if action >= len(self.base_actions):
            reward += 0.05
            
        return reward
        
    def _check_task_completion(self, url: str) -> bool:
        """Check if the task is completed based on current URL.
        
        Override this method for custom tasks.
        """
        # Default task: navigate from example.com to iana.org
        return 'iana.org' in url.lower()
        
    def _is_done(self, obs: Dict[str, Any]) -> bool:
        """Check if the episode should terminate."""
        # Terminate if max steps reached
        if self.step_count >= self.max_steps:
            return True
            
        # Check task completion
        try:
            state_response = requests.get(f"{self.api_url}/state", timeout=2.0)
            if state_response.status_code == 200:
                state_data = state_response.json()
                current_url = state_data.get('url', '')
                if self._check_task_completion(current_url):
                    return True
        except requests.exceptions.RequestException:
            pass
            
        return False
        
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Reset the environment to initial state."""
        super().reset(seed=seed)
        
        self.step_count = 0
        self.episode_reward = 0.0
        self.last_url = ""
        
        # Navigate to start URL
        result = self._execute_command(f"open {self.start_url}")
        if not result.get('success', False):
            self.logger.warning(f"Failed to navigate to start URL: {result}")
            
        # Wait for page to load
        self._wait_for_page_load()
        
        # Get initial observation
        self.current_obs = self._get_observation()
        
        info = {
            'step_count': self.step_count,
            'episode_reward': self.episode_reward,
            'start_url': self.start_url
        }
        
        return self.current_obs, info
        
    def step(self, action: int) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        """Execute one environment step."""
        self.step_count += 1
        
        # Convert action to command/click
        command, element_id = self._action_to_command(action)
        
        # Execute action
        if element_id is not None:
            result = self._click_element(element_id)
        else:
            result = self._execute_command(command)
        
        # Wait briefly for action to take effect
        if result.get('success', False):
            if element_id is not None or 'open' in command:
                self._wait_for_page_load(max_wait=2.0)
            else:
                time.sleep(0.3)  # Short wait for other actions
        
        # Get new observation
        obs = self._get_observation()
        
        # Calculate reward
        info = {
            'step_count': self.step_count,
            'action': action,
            'command': command,
            'element_id': element_id,
            'action_result': result
        }
        
        reward = self._calculate_reward(obs, action, info)
        self.episode_reward += reward
        
        # Check if done
        terminated = self._is_done(obs)
        truncated = False  # We use terminated for all endings
        
        # Update current observation
        self.current_obs = obs
        
        info.update({
            'episode_reward': self.episode_reward,
            'terminated': terminated
        })
        
        return obs, reward, terminated, truncated, info
        
    def render(self, mode: str = 'human') -> Optional[np.ndarray]:
        """Render the environment.
        
        For this environment, rendering means showing the browser window.
        """
        if mode == 'human':
            # Browser is already visible
            return None
        elif mode == 'rgb_array':
            # Return screenshot if available
            if self.include_screenshot and self.current_obs:
                return self.current_obs.get('screenshot')
            return None
        else:
            raise NotImplementedError(f"Render mode '{mode}' not supported")
            
    def close(self) -> None:
        """Clean up environment resources."""
        # Could send a quit command to browser if needed
        pass
        
    def get_action_meanings(self) -> List[str]:
        """Get human-readable action descriptions."""
        meanings = self.base_actions.copy()
        
        for i in range(self.max_elements):
            meanings.append(f"click_element_{i}")
            
        return meanings


class SimpleNavigationEnv(QuteEnv):
    """Simple navigation task: go from example.com to iana.org."""
    
    def __init__(self, **kwargs):
        kwargs.setdefault('start_url', 'https://example.com')
        kwargs.setdefault('max_steps', 50)
        super().__init__(**kwargs)
        
    def _check_task_completion(self, url: str) -> bool:
        """Task completed when reaching iana.org."""
        return 'iana.org' in url.lower()
        
    def _calculate_reward(self, obs: Dict[str, Any], action: int, info: Dict[str, Any]) -> float:
        """Custom reward for navigation task."""
        reward = super()._calculate_reward(obs, action, info)
        
        # Additional reward for successful navigation
        try:
            state_response = requests.get(f"{self.api_url}/state", timeout=2.0)
            if state_response.status_code == 200:
                state_data = state_response.json()
                current_url = state_data.get('url', '')
                
                # Large reward for reaching target
                if 'iana.org' in current_url.lower():
                    reward += 10.0
                    
                # Medium reward for clicking "More information" link
                if action >= len(self.base_actions) and 'example.com' in current_url:
                    reward += 2.0
                    
        except requests.exceptions.RequestException:
            pass
            
        return reward


def make_simple_task_env(**kwargs) -> QuteEnv:
    """Create a simple task environment.
    
    Task: Navigate to example.com and click "More information" link.
    """
    return SimpleNavigationEnv(**kwargs)


if __name__ == "__main__":
    # Simple test
    env = make_simple_task_env()
    
    obs, info = env.reset()
    print(f"Initial observation shapes:")
    for key, value in obs.items():
        if isinstance(value, np.ndarray):
            print(f"  {key}: {value.shape}")
        else:
            print(f"  {key}: {value}")
    
    # Take a few random actions
    for i in range(5):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"Step {i+1}: action={action}, reward={reward:.3f}, done={terminated}")
        
        if terminated or truncated:
            break
            
    env.close()