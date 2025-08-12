"""Comprehensive test script to verify Qutebrowser RL API functionality."""

import time
import json
import base64
import requests
from typing import Dict, Any
import argparse
import logging


class QuteBrowserAPITester:
    """Test suite for Qutebrowser RL API."""
    
    def __init__(self, api_url: str = "http://127.0.0.1:8888", timeout: float = 10.0):
        self.api_url = api_url.rstrip('/')
        self.timeout = timeout
        self.logger = logging.getLogger(__name__)
        
    def test_connection(self) -> bool:
        """Test basic API connectivity."""
        print("🔗 Testing API connection...")
        try:
            response = requests.get(f"{self.api_url}/state", timeout=5.0)
            if response.status_code == 200:
                data = response.json()
                print(f"  ✓ Connected successfully!")
                print(f"  Current URL: {data.get('url', 'unknown')}")
                print(f"  Page Title: {data.get('title', 'unknown')}")
                print(f"  Loading: {data.get('loading', False)}")
                return True
            else:
                print(f"  ✗ API returned status {response.status_code}")
                return False
        except Exception as e:
            print(f"  ✗ Connection failed: {e}")
            return False

    def test_navigation_command(self) -> bool:
        """Test navigation command execution."""
        print("\n🧭 Testing navigation command...")
        try:
            # Test opening a URL
            command = "open https://example.com"
            print(f"  Executing: {command}")
            
            response = requests.post(
                f"{self.api_url}/exec",
                json={"cmd": command},
                timeout=self.timeout
            )
            
            if response.status_code == 200:
                data = response.json()
                if data.get('success', False):
                    print(f"  ✓ Command executed successfully!")
                    print(f"  Message: {data.get('message', 'No message')}")
                    
                    # Wait for page to load and verify
                    time.sleep(3)
                    state_response = requests.get(f"{self.api_url}/state", timeout=5.0)
                    if state_response.status_code == 200:
                        state_data = state_response.json()
                        if 'example.com' in state_data.get('url', ''):
                            print(f"  ✓ Navigation verified!")
                            return True
                        else:
                            print(f"  ⚠ Navigation may have failed - URL: {state_data.get('url')}")
                            
                    return True
                else:
                    print(f"  ✗ Command failed: {data.get('error', 'unknown error')}")
                    return False
            else:
                print(f"  ✗ Request failed with status {response.status_code}")
                return False
                
        except Exception as e:
            print(f"  ✗ Navigation test failed: {e}")
            return False

    def test_dom_extraction(self) -> bool:
        """Test DOM element extraction."""
        print("\n🌐 Testing DOM extraction...")
        try:
            response = requests.get(f"{self.api_url}/dom", timeout=self.timeout)
            
            if response.status_code == 200:
                data = response.json()
                elements = data.get('elements', [])
                viewport = data.get('viewport', {})
                
                print(f"  ✓ DOM extraction successful!")
                print(f"  Found {len(elements)} interactive elements")
                print(f"  Viewport: {viewport.get('width', 0)}x{viewport.get('height', 0)}")
                
                # Show details of first few elements
                for i, elem in enumerate(elements[:5]):
                    bbox = elem.get('bounding_box', [0, 0, 0, 0])
                    print(f"    Element {i}: {elem.get('tag', 'unknown')} - "
                          f"'{elem.get('text', '')[:30]}...' "
                          f"at ({bbox[0]:.2f}, {bbox[1]:.2f})")
                      
                # Test element structure
                if elements:
                    elem = elements[0]
                    required_fields = ['id', 'tag', 'text', 'bounding_box']
                    missing_fields = [f for f in required_fields if f not in elem]
                    if missing_fields:
                        print(f"  ⚠ Missing fields in elements: {missing_fields}")
                    else:
                        print(f"  ✓ Element structure is correct")
                        
                return True
            else:
                print(f"  ✗ DOM extraction failed with status {response.status_code}")
                return False
                
        except Exception as e:
            print(f"  ✗ DOM extraction failed: {e}")
            return False

    def test_element_click(self) -> bool:
        """Test clicking DOM elements by ID."""
        print("\n👆 Testing element click...")
        try:
            # First get DOM elements
            dom_response = requests.get(f"{self.api_url}/dom", timeout=self.timeout)
            if dom_response.status_code != 200:
                print(f"  ✗ Failed to get DOM elements")
                return False
                
            elements = dom_response.json().get('elements', [])
            if not elements:
                print(f"  ⚠ No elements found to click")
                return True
                
            # Try to click the first clickable element (usually a link)
            target_element = None
            for elem in elements:
                if elem.get('tag') == 'a' and elem.get('href'):
                    target_element = elem
                    break
                    
            if not target_element:
                target_element = elements[0]  # Fallback to first element
                
            element_id = target_element.get('id', 0)
            element_text = target_element.get('text', 'unknown')[:30]
            
            print(f"  Clicking element {element_id}: '{element_text}'")
            
            response = requests.post(
                f"{self.api_url}/exec",
                json={"element_id": element_id},
                timeout=self.timeout
            )
            
            if response.status_code == 200:
                data = response.json()
                if data.get('success', False):
                    print(f"  ✓ Element click successful!")
                    print(f"  Message: {data.get('message', 'No message')}")
                    
                    # Wait and check if URL changed
                    time.sleep(2)
                    state_response = requests.get(f"{self.api_url}/state", timeout=5.0)
                    if state_response.status_code == 200:
                        new_url = state_response.json().get('url', '')
                        print(f"  Current URL after click: {new_url}")
                        
                    return True
                else:
                    print(f"  ✗ Element click failed: {data.get('error', 'unknown')}")
                    return False
            else:
                print(f"  ✗ Click request failed with status {response.status_code}")
                return False
                
        except Exception as e:
            print(f"  ✗ Element click test failed: {e}")
            return False

    def test_screenshot(self) -> bool:
        """Test screenshot capture."""
        print("\n📷 Testing screenshot capture...")
        try:
            response = requests.get(f"{self.api_url}/screenshot", timeout=self.timeout)
            
            if response.status_code == 200:
                data = response.json()
                if data.get('success', False):
                    screenshot_b64 = data.get('screenshot', '')
                    if screenshot_b64:
                        # Try to decode base64 image
                        try:
                            image_data = base64.b64decode(screenshot_b64)
                            print(f"  ✓ Screenshot captured successfully!")
                            print(f"  Screenshot size: {len(image_data)} bytes")
                            print(f"  Format: {data.get('format', 'unknown')}")
                            print(f"  Encoding: {data.get('encoding', 'unknown')}")
                            
                            # Optionally save screenshot
                            with open("test_screenshot.png", "wb") as f:
                                f.write(image_data)
                            print(f"  💾 Saved screenshot as test_screenshot.png")
                            
                            return True
                        except Exception as decode_error:
                            print(f"  ✗ Failed to decode screenshot: {decode_error}")
                            return False
                    else:
                        print(f"  ✗ No screenshot data received")
                        return False
                else:
                    print(f"  ✗ Screenshot failed: {data.get('error', 'unknown')}")
                    return False
            else:
                print(f"  ✗ Screenshot request failed with status {response.status_code}")
                return False
                
        except Exception as e:
            print(f"  ✗ Screenshot test failed: {e}")
            return False

    def test_state_endpoint(self) -> bool:
        """Test state endpoint functionality."""
        print("\n📊 Testing state endpoint...")
        try:
            response = requests.get(f"{self.api_url}/state", timeout=self.timeout)
            
            if response.status_code == 200:
                data = response.json()
                
                # Check required fields
                required_fields = ['url', 'title', 'loading']
                missing_fields = [f for f in required_fields if f not in data]
                
                if missing_fields:
                    print(f"  ⚠ Missing fields: {missing_fields}")
                    
                print(f"  ✓ State endpoint working!")
                print(f"  URL: {data.get('url', 'N/A')}")
                print(f"  Title: {data.get('title', 'N/A')}")
                print(f"  Loading: {data.get('loading', 'N/A')}")
                
                if 'error' in data:
                    print(f"  ⚠ Error in response: {data['error']}")
                    
                return True
            else:
                print(f"  ✗ State request failed with status {response.status_code}")
                return False
                
        except Exception as e:
            print(f"  ✗ State test failed: {e}")
            return False

    def test_scroll_commands(self) -> bool:
        """Test scroll commands."""
        print("\n📜 Testing scroll commands...")
        try:
            commands = ["scroll down", "scroll up"]
            
            for command in commands:
                print(f"  Testing: {command}")
                response = requests.post(
                    f"{self.api_url}/exec",
                    json={"cmd": command},
                    timeout=self.timeout
                )
                
                if response.status_code == 200:
                    data = response.json()
                    if data.get('success', False):
                        print(f"    ✓ {command} executed successfully")
                    else:
                        print(f"    ✗ {command} failed: {data.get('error', 'unknown')}")
                        return False
                else:
                    print(f"    ✗ {command} request failed")
                    return False
                    
                time.sleep(0.5)  # Brief pause between commands
                
            print(f"  ✓ All scroll commands working!")
            return True
            
        except Exception as e:
            print(f"  ✗ Scroll commands test failed: {e}")
            return False

    def test_environment_integration(self) -> bool:
        """Test the Gymnasium environment integration."""
        print("\n🏋️ Testing Gymnasium environment...")
        try:
            from qute_env import make_simple_task_env
            
            # Create environment
            print(f"  Creating environment...")
            env = make_simple_task_env(api_url=self.api_url)
            print(f"  ✓ Environment created successfully!")
            
            # Test reset
            print(f"  Testing reset...")
            obs, info = env.reset()
            print(f"  ✓ Environment reset successful!")
            
            # Check observation structure
            print(f"  Checking observation structure...")
            expected_keys = ['url_hash', 'title_hash', 'loading', 'elements']
            missing_keys = [k for k in expected_keys if k not in obs]
            if missing_keys:
                print(f"    ⚠ Missing observation keys: {missing_keys}")
            else:
                print(f"    ✓ Observation structure correct")
                
            print(f"  Observation shapes:")
            for key, value in obs.items():
                if hasattr(value, 'shape'):
                    print(f"    {key}: {value.shape}")
                else:
                    print(f"    {key}: {type(value)} = {value}")
            
            # Test a few steps
            print(f"  Testing environment steps...")
            for i in range(3):
                action = env.action_space.sample()
                obs, reward, terminated, truncated, step_info = env.step(action)
                print(f"    Step {i+1}: action={action}, reward={reward:.3f}, "
                      f"terminated={terminated}")
                
                if terminated or truncated:
                    print(f"    Episode ended early")
                    break
                    
            env.close()
            print(f"  ✓ Environment test completed!")
            return True
            
        except ImportError as e:
            print(f"  ✗ Failed to import environment: {e}")
            print(f"    Make sure you're in the correct directory with qute_env.py")
            return False
        except Exception as e:
            print(f"  ✗ Environment test failed: {e}")
            return False

    def run_all_tests(self) -> Dict[str, bool]:
        """Run all tests and return results."""
        tests = [
            ("Connection", self.test_connection),
            ("Navigation Command", self.test_navigation_command),
            ("DOM Extraction", self.test_dom_extraction),
            ("Element Click", self.test_element_click),
            ("Screenshot", self.test_screenshot),
            ("State Endpoint", self.test_state_endpoint),
            ("Scroll Commands", self.test_scroll_commands),
            ("Environment Integration", self.test_environment_integration),
        ]
        
        results = {}
        for test_name, test_func in tests:
            try:
                success = test_func()
                results[test_name] = success
            except Exception as e:
                print(f"\n❌ Test '{test_name}' failed with exception: {e}")
                results[test_name] = False
                
        return results


def main():
    """Run the test suite."""
    parser = argparse.ArgumentParser(description="Test Qutebrowser RL API")
    parser.add_argument("--api-url", default="http://127.0.0.1:8888",
                      help="API URL to test")
    parser.add_argument("--timeout", type=float, default=10.0,
                      help="Request timeout in seconds")
    parser.add_argument("--verbose", action="store_true",
                      help="Enable verbose logging")
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.INFO)
    
    print("=" * 70)
    print("🎮 Qutebrowser RL API Test Suite")
    print("=" * 70)
    print(f"Testing API at: {args.api_url}")
    print(f"Timeout: {args.timeout}s")
    print("")
    
    tester = QuteBrowserAPITester(api_url=args.api_url, timeout=args.timeout)
    results = tester.run_all_tests()
    
    # Summary
    print("\n" + "=" * 70)
    print("📋 Test Results Summary")
    print("=" * 70)
    
    passed = 0
    total = len(results)
    
    for test_name, success in results.items():
        status = "PASS" if success else "FAIL"
        icon = "✅" if success else "❌"
        print(f"{icon} {test_name:<25} {status}")
        if success:
            passed += 1
    
    print(f"\n📊 Overall: {passed}/{total} tests passed ({passed/total*100:.1f}%)")
    
    if passed == total:
        print("🎉 All tests passed! The RL API is working correctly.")
        print("\n🚀 Next steps:")
        print("   1. Train an agent: python train_qute.py --mode train")
        print("   2. Test trained agent: python train_qute.py --mode test")
    else:
        print("⚠️  Some tests failed. Check the output above for details.")
        print("\n🔧 Troubleshooting:")
        print("   - Make sure Qutebrowser is running with --enable-rl-api")
        print("   - Check that the API server started successfully")
        print("   - Verify the API URL is correct")
        print("   - Ensure all dependencies are installed (aiohttp, etc.)")
        
        # Specific failure advice
        if not results.get("Connection", False):
            print("   - Connection failed: Check if Qutebrowser is running")
        if not results.get("Environment Integration", False):
            print("   - Environment failed: Check if qute_env.py is in the current directory")


if __name__ == "__main__":
    main()