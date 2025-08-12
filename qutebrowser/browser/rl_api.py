# SPDX-FileCopyrightText: Jayant Attri
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Reinforcement Learning API for external control of Qutebrowser.

This module provides an HTTP/WebSocket API that allows external RL environments
to control Qutebrowser programmatically by executing commands and extracting
observations (DOM, screenshots, page state).
"""

import asyncio
import json
import logging
import base64
import io
import threading
from typing import Dict, List, Any, Optional, Union, Tuple
from collections.abc import Awaitable

import aiohttp
from aiohttp import web, WSMsgType
from qutebrowser.qt.core import (QObject, pyqtSignal, QTimer, QBuffer, QByteArray, 
                                 QMetaObject, Qt, pyqtSlot)
from qutebrowser.qt.gui import QPixmap
from qutebrowser.qt.webenginecore import QWebEnginePage

from qutebrowser.commands import runners
from qutebrowser.utils import objreg, message, log, usertypes
from qutebrowser.misc import objects
from qutebrowser.browser import browsertab


class RLApiServer(QObject):
    """HTTP/WebSocket server for RL API endpoints."""
    
    # Signals for Qt integration
    navigation_started = pyqtSignal(str)  # url
    navigation_finished = pyqtSignal(str)  # url
    url_changed = pyqtSignal(str)  # url
    
    def __init__(self, port: int = 8888, host: str = "127.0.0.1"):
        super().__init__()
        self.port = port
        self.host = host
        self.app: Optional[web.Application] = None
        self.runner: Optional[web.AppRunner] = None
        self.site: Optional[web.TCPSite] = None
        self.websockets: List[web.WebSocketResponse] = []
        self.pending_results: Dict[str, asyncio.Future] = {}
        self.result_counter = 0
        self.result_lock = threading.Lock()
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        
        # Connect to browser signals for event streaming
        self._connect_browser_signals()
        
    def _connect_browser_signals(self) -> None:
        """Connect to browser signals for event streaming."""
        # Connect signals for navigation events
        self.navigation_started.connect(self._on_navigation_started)
        self.navigation_finished.connect(self._on_navigation_finished)
        self.url_changed.connect(self._on_url_changed)
        
    @pyqtSlot(str)
    def _on_navigation_started(self, url: str) -> None:
        """Handle navigation started event."""
        asyncio.create_task(self.broadcast_event({
            'type': 'load_started',
            'url': url
        }))
        
    @pyqtSlot(str)
    def _on_navigation_finished(self, url: str) -> None:
        """Handle navigation finished event."""
        asyncio.create_task(self.broadcast_event({
            'type': 'load_finished',
            'url': url
        }))
        
    @pyqtSlot(str)
    def _on_url_changed(self, url: str) -> None:
        """Handle URL changed event."""
        asyncio.create_task(self.broadcast_event({
            'type': 'url_changed',
            'url': url
        }))
        
    async def start_server(self) -> None:
        """Start the HTTP/WebSocket server."""
        self.app = web.Application()
        
        # Setup routes
        self.app.router.add_post('/exec', self.handle_exec_command)
        self.app.router.add_get('/dom', self.handle_get_dom)
        self.app.router.add_get('/screenshot', self.handle_get_screenshot)
        self.app.router.add_get('/state', self.handle_get_state)
        self.app.router.add_get('/events', self.handle_websocket)
        
        # CORS for development
        self.app.router.add_options('/{path:.*}', self.handle_options)
        
        self.runner = web.AppRunner(self.app)
        await self.runner.setup()
        
        self.site = web.TCPSite(self.runner, self.host, self.port)
        await self.site.start()
        
        log.init.info(f"RL API server started on {self.host}:{self.port}")
        
    async def stop_server(self) -> None:
        """Stop the HTTP/WebSocket server."""
        # Close all WebSocket connections
        for ws in self.websockets.copy():
            if not ws.closed:
                await ws.close()
        self.websockets.clear()
        
        # Cancel pending results
        for future in self.pending_results.values():
            if not future.done():
                future.cancel()
        self.pending_results.clear()
        
        if self.site:
            await self.site.stop()
        if self.runner:
            await self.runner.cleanup()
        log.init.info("RL API server stopped")
        
    def _get_next_result_id(self) -> str:
        """Get next unique result ID."""
        with self.result_lock:
            self.result_counter += 1
            return f"result_{self.result_counter}"
        
    async def handle_options(self, request: web.Request) -> web.Response:
        """Handle CORS preflight requests."""
        headers = {
            'Access-Control-Allow-Origin': '*',
            'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
            'Access-Control-Allow-Headers': 'Content-Type',
        }
        return web.Response(headers=headers)
        
    def _add_cors_headers(self, response: web.Response) -> None:
        """Add CORS headers to response."""
        response.headers['Access-Control-Allow-Origin'] = '*'
        response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
        response.headers['Access-Control-Allow-Headers'] = 'Content-Type'
        
    async def handle_exec_command(self, request: web.Request) -> web.Response:
        """Handle POST /exec - Execute qutebrowser command or click element."""
        try:
            data = await request.json()
            command = data.get('cmd', '').strip()
            element_id = data.get('element_id')
            
            if not command and element_id is None:
                response = web.json_response({
                    'error': 'Missing "cmd" parameter or "element_id"'
                }, status=400)
                self._add_cors_headers(response)
                return response
            
            # Handle element click by ID
            if element_id is not None:
                result = await self._click_element_by_id(element_id)
            else:
                # Execute qutebrowser command
                result = await self._execute_command(command)
            
            response_data = {
                'success': result.get('success', True),
                'message': result.get('message', 'Command executed'),
            }
            
            if command:
                response_data['command'] = command
            if element_id is not None:
                response_data['element_id'] = element_id
                
            if 'error' in result:
                response_data['error'] = result['error']
                response_data['success'] = False
                
            response = web.json_response(response_data)
            self._add_cors_headers(response)
            return response
            
        except json.JSONDecodeError:
            response = web.json_response({
                'error': 'Invalid JSON payload'
            }, status=400)
            self._add_cors_headers(response)
            return response
        except Exception as e:
            self.logger.exception("Error executing command")
            response = web.json_response({
                'error': f'Internal server error: {str(e)}'
            }, status=500)
            self._add_cors_headers(response)
            return response
            
    async def handle_get_dom(self, request: web.Request) -> web.Response:
        """Handle GET /dom - Extract interactable DOM elements."""
        try:
            dom_data = await self._extract_dom()
            response = web.json_response(dom_data)
            self._add_cors_headers(response)
            return response
        except Exception as e:
            self.logger.exception("Error extracting DOM")
            response = web.json_response({
                'error': f'Failed to extract DOM: {str(e)}'
            }, status=500)
            self._add_cors_headers(response)
            return response
            
    async def handle_get_screenshot(self, request: web.Request) -> web.Response:
        """Handle GET /screenshot - Take screenshot and return as base64 PNG."""
        try:
            screenshot_data = await self._take_screenshot()
            
            if screenshot_data:
                # Return base64 encoded PNG
                screenshot_b64 = base64.b64encode(screenshot_data).decode('utf-8')
                response = web.json_response({
                    'success': True,
                    'screenshot': screenshot_b64,
                    'format': 'png',
                    'encoding': 'base64'
                })
            else:
                response = web.json_response({
                    'success': False,
                    'error': 'Failed to capture screenshot'
                }, status=500)
                
            self._add_cors_headers(response)
            return response
        except Exception as e:
            self.logger.exception("Error taking screenshot")
            response = web.json_response({
                'success': False,
                'error': f'Failed to take screenshot: {str(e)}'
            }, status=500)
            self._add_cors_headers(response)
            return response
            
    async def handle_get_state(self, request: web.Request) -> web.Response:
        """Handle GET /state - Get current page state."""
        try:
            state_data = await self._get_page_state()
            response = web.json_response(state_data)
            self._add_cors_headers(response)
            return response
        except Exception as e:
            self.logger.exception("Error getting page state")
            response = web.json_response({
                'error': f'Failed to get page state: {str(e)}'
            }, status=500)
            self._add_cors_headers(response)
            return response
            
    async def handle_websocket(self, request: web.Request) -> web.WebSocketResponse:
        """Handle WebSocket connection for events."""
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        
        self.websockets.append(ws)
        self.logger.info("WebSocket client connected")
        
        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    # Echo or handle client messages if needed
                    pass
                elif msg.type == WSMsgType.ERROR:
                    self.logger.error(f'WebSocket error: {ws.exception()}')
        except Exception as e:
            self.logger.exception("WebSocket error")
        finally:
            if ws in self.websockets:
                self.websockets.remove(ws)
            self.logger.info("WebSocket client disconnected")
            
        return ws
        
    async def broadcast_event(self, event_data: Dict[str, Any]) -> None:
        """Broadcast event to all connected WebSocket clients."""
        if not self.websockets:
            return
            
        message_str = json.dumps(event_data)
        disconnected = []
        
        for ws in self.websockets:
            try:
                await ws.send_str(message_str)
            except Exception as e:
                self.logger.warning(f"Failed to send to WebSocket client: {e}")
                disconnected.append(ws)
                
        # Remove disconnected clients
        for ws in disconnected:
            if ws in self.websockets:
                self.websockets.remove(ws)
                
    async def _execute_command(self, command: str) -> Dict[str, Any]:
        """Execute a qutebrowser command using thread-safe Qt calls."""
        loop = asyncio.get_event_loop()
        future = loop.create_future()
        result_id = self._get_next_result_id()
        self.pending_results[result_id] = future
        
        def execute_in_main_thread():
            try:
                # Get the current window and tab
                win_id = self._get_current_window_id()
                if win_id is None:
                    self._set_result(result_id, {
                        'success': False,
                        'error': 'No active window found'
                    })
                    return
                    
                # Create command runner and execute
                tabbed_browser = objreg.get('tabbed-browser', scope='window', window=win_id)
                command_runner = runners.CommandRunner(win_id, parent=tabbed_browser)
                
                # Execute command safely
                command_runner.run_safely(command)
                
                self._set_result(result_id, {
                    'success': True,
                    'message': f'Command "{command}" executed successfully'
                })
                
            except Exception as e:
                self._set_result(result_id, {
                    'success': False,
                    'error': str(e)
                })
                
        # Schedule execution in main thread using Qt
        QTimer.singleShot(0, execute_in_main_thread)
        
        try:
            return await future
        finally:
            self.pending_results.pop(result_id, None)
            
    async def _click_element_by_id(self, element_id: int) -> Dict[str, Any]:
        """Click DOM element by ID using thread-safe Qt calls."""
        loop = asyncio.get_event_loop()
        future = loop.create_future()
        result_id = self._get_next_result_id()
        self.pending_results[result_id] = future
        
        def click_in_main_thread():
            try:
                current_tab = self._get_current_tab()
                if current_tab is None:
                    self._set_result(result_id, {
                        'success': False,
                        'error': 'No active tab found'
                    })
                    return
                    
                # JavaScript to click element by ID
                js_code = f"""
                (function() {{
                    const elements = Array.from(document.querySelectorAll(
                        'a[href], button, input[type="button"], input[type="submit"], [onclick], [role="button"], [tabindex]:not([tabindex="-1"])'
                    ));
                    if (elements[{element_id}]) {{
                        elements[{element_id}].click();
                        return {{success: true, element_tag: elements[{element_id}].tagName}};
                    }}
                    return {{success: false, error: 'Element not found'}};
                }})();
                """
                
                def js_callback(result):
                    if result and result.get('success'):
                        self._set_result(result_id, {
                            'success': True,
                            'message': f'Clicked element {element_id} ({result.get("element_tag", "unknown")})'
                        })
                    else:
                        self._set_result(result_id, {
                            'success': False,
                            'error': result.get('error', 'Failed to click element')
                        })
                    
                # Execute JavaScript
                page = current_tab._widget.page()
                if hasattr(page, 'runJavaScript'):
                    page.runJavaScript(js_code, js_callback)  # type: ignore
                else:
                    # Fallback for older Qt versions
                    js_callback({'success': False, 'error': 'JavaScript execution not supported'})
                
            except Exception as e:
                self._set_result(result_id, {
                    'success': False,
                    'error': str(e)
                })
                
        # Schedule execution in main thread
        QTimer.singleShot(0, click_in_main_thread)
        
        try:
            return await future
        finally:
            self.pending_results.pop(result_id, None)
            
    def _set_result(self, result_id: str, result: Union[Dict[str, Any], bytes, None]) -> None:
        """Set result for pending operation."""
        future = self.pending_results.get(result_id)
        if future and not future.done():
            future.set_result(result)
            
    async def _extract_dom(self) -> Dict[str, Any]:
        """Extract interactable DOM elements with normalized coordinates."""
        loop = asyncio.get_event_loop()
        future = loop.create_future()
        result_id = self._get_next_result_id()
        self.pending_results[result_id] = future
        
        def extract_in_main_thread():
            try:
                current_tab = self._get_current_tab()
                if current_tab is None:
                    self._set_result(result_id, {
                        'error': 'No active tab found',
                        'elements': []
                    })
                    return
                    
                # JavaScript to extract interactive elements with viewport normalization
                js_code = """
                (function() {
                    const elements = [];
                    const selectors = [
                        'a[href]', 'button', 'input[type="button"]', 'input[type="submit"]',
                        'input[type="text"]', 'input[type="password"]', 'input[type="email"]',
                        'textarea', 'select', '[onclick]', '[role="button"]',
                        '[tabindex]:not([tabindex="-1"])'
                    ];
                    
                    const viewport = {
                        width: window.innerWidth,
                        height: window.innerHeight
                    };
                    
                    let id = 0;
                    selectors.forEach(selector => {
                        document.querySelectorAll(selector).forEach(el => {
                            const rect = el.getBoundingClientRect();
                            // Only include visible elements
                            if (rect.width > 0 && rect.height > 0 && 
                                rect.top >= 0 && rect.left >= 0 &&
                                rect.bottom <= viewport.height && 
                                rect.right <= viewport.width) {
                                
                                const elementData = {
                                    id: id++,
                                    tag: el.tagName.toLowerCase(),
                                    text: (el.textContent || el.value || el.placeholder || '').trim().substring(0, 100),
                                    href: el.href || '',
                                    // Normalize coordinates to viewport (0-1)
                                    bounding_box: [
                                        rect.x / viewport.width,
                                        rect.y / viewport.height,
                                        rect.width / viewport.width,
                                        rect.height / viewport.height
                                    ],
                                    type: el.type || '',
                                    name: el.name || '',
                                    id_attr: el.id || '',
                                    classes: Array.from(el.classList).join(' ')
                                };
                                elements.push(elementData);
                            }
                        });
                    });
                    
                    return {elements: elements.slice(0, 100), viewport: viewport}; // Limit to 100 elements
                })();
                """
                
                def js_callback(result):
                    if result is None:
                        result = {'elements': [], 'viewport': {'width': 800, 'height': 600}}
                    self._set_result(result_id, {
                        'elements': result.get('elements', []),
                        'count': len(result.get('elements', [])),
                        'viewport': result.get('viewport', {'width': 800, 'height': 600})
                    })
                    
                # Execute JavaScript
                page = current_tab._widget.page()
                if hasattr(page, 'runJavaScript'):
                    page.runJavaScript(js_code, js_callback)  # type: ignore
                else:
                    # Fallback
                    js_callback({'elements': [], 'viewport': {'width': 800, 'height': 600}})
                
            except Exception as e:
                self._set_result(result_id, {
                    'error': str(e),
                    'elements': []
                })
                
        # Schedule execution in main thread
        QTimer.singleShot(0, extract_in_main_thread)
        
        try:
            return await future
        finally:
            self.pending_results.pop(result_id, None)
            
    async def _take_screenshot(self) -> Optional[bytes]:
        """Take screenshot of current page using thread-safe Qt calls."""
        loop = asyncio.get_event_loop()
        future = loop.create_future()
        result_id = self._get_next_result_id()
        self.pending_results[result_id] = future
        
        def screenshot_in_main_thread():
            try:
                current_tab = self._get_current_tab()
                if current_tab is None:
                    self._set_result(result_id, None)
                    return
                    
                # Take screenshot using Qt
                pixmap = current_tab._widget.grab()
                
                # Convert to PNG bytes
                byte_array = QByteArray()
                buffer = QBuffer(byte_array)
                buffer.open(QBuffer.OpenModeFlag.WriteOnly)
                success = pixmap.save(buffer, "PNG")  # type: ignore
                
                if success:
                    self._set_result(result_id, bytes(byte_array.data()))
                else:
                    self._set_result(result_id, None)
                
            except Exception as e:
                self.logger.exception("Error taking screenshot")
                self._set_result(result_id, None)
                
        # Schedule execution in main thread
        QTimer.singleShot(0, screenshot_in_main_thread)
        
        try:
            return await future
        finally:
            self.pending_results.pop(result_id, None)
            
    async def _get_page_state(self) -> Dict[str, Any]:
        """Get current page state using thread-safe Qt calls."""
        loop = asyncio.get_event_loop()
        future = loop.create_future()
        result_id = self._get_next_result_id()
        self.pending_results[result_id] = future
        
        def get_state_in_main_thread():
            try:
                current_tab = self._get_current_tab()
                if current_tab is None:
                    self._set_result(result_id, {
                        'error': 'No active tab found',
                        'url': '',
                        'title': '',
                        'loading': False
                    })
                    return
                    
                url = current_tab.url().toString()
                title = current_tab.title()
                loading = getattr(current_tab, 'is_loading', False)
                
                self._set_result(result_id, {
                    'url': url,
                    'title': title,
                    'loading': loading
                })
                
            except Exception as e:
                self._set_result(result_id, {
                    'error': str(e),
                    'url': '',
                    'title': '',
                    'loading': False
                })
                
        # Schedule execution in main thread
        QTimer.singleShot(0, get_state_in_main_thread)
        
        try:
            return await future
        finally:
            self.pending_results.pop(result_id, None)
            
    def _get_current_window_id(self) -> Optional[int]:
        """Get the current window ID."""
        try:
            app = objects.qapp
            if app is None:
                return None
                
            active_window = app.activeWindow()
            if active_window is None:
                # Try to get any available window
                windows = objreg.window_registry
                if windows:
                    return next(iter(windows.keys()))
                return None
                
            # Find window ID for active window
            for win_id, window in objreg.window_registry.items():
                if window is active_window:
                    return win_id
                    
            return None
        except Exception:
            return None
            
    def _get_current_tab(self) -> Optional[browsertab.AbstractTab]:
        """Get the current active tab."""
        try:
            win_id = self._get_current_window_id()
            if win_id is None:
                return None
                
            tabbed_browser = objreg.get('tabbed-browser', scope='window', window=win_id)
            return tabbed_browser.widget.currentWidget()
        except Exception:
            return None


# Global server instance
_rl_server: Optional[RLApiServer] = None
_server_thread: Optional[threading.Thread] = None
_server_loop: Optional[asyncio.AbstractEventLoop] = None


async def start_rl_api(port: int = 8888, host: str = "127.0.0.1") -> None:
    """Start the RL API server."""
    global _rl_server
    
    if _rl_server is not None:
        log.init.warning("RL API server already running")
        return
        
    _rl_server = RLApiServer(port=port, host=host)
    await _rl_server.start_server()
    
    
async def stop_rl_api() -> None:
    """Stop the RL API server."""
    global _rl_server
    
    if _rl_server is not None:
        await _rl_server.stop_server()
        _rl_server = None
        

def broadcast_navigation_event(url: str, event_type: str = 'url_changed') -> None:
    """Broadcast navigation event to connected clients."""
    global _rl_server
    
    if _rl_server is not None:
        # Emit appropriate signal based on event type
        if event_type == 'load_started':
            _rl_server.navigation_started.emit(url)
        elif event_type == 'load_finished':
            _rl_server.navigation_finished.emit(url)
        else:
            _rl_server.url_changed.emit(url)


def is_server_running() -> bool:
    """Check if RL API server is running."""
    return _rl_server is not None


def start_server_thread(port: int = 8888, host: str = "127.0.0.1") -> None:
    """Start the RL API server in a separate thread."""
    global _server_thread, _server_loop
    
    if _server_thread is not None and _server_thread.is_alive():
        log.init.warning("RL API server thread already running")
        return
    
    def run_server():
        global _server_loop
        _server_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(_server_loop)
        
        try:
            _server_loop.run_until_complete(start_rl_api(port=port, host=host))
            _server_loop.run_forever()
        except Exception as e:
            log.init.error(f"RL API server error: {e}")
        finally:
            if _server_loop and not _server_loop.is_closed():
                _server_loop.run_until_complete(stop_rl_api())
                _server_loop.close()
    
    _server_thread = threading.Thread(target=run_server, daemon=True)
    _server_thread.start()
    log.init.info(f"RL API server thread started on {host}:{port}")


def stop_server_thread() -> None:
    """Stop the RL API server thread."""
    global _server_thread, _server_loop
    
    if _server_loop and not _server_loop.is_closed():
        # Schedule stop in the server's event loop
        _server_loop.call_soon_threadsafe(
            lambda: asyncio.create_task(stop_rl_api())
        )
        _server_loop.call_soon_threadsafe(_server_loop.stop)
    
    if _server_thread and _server_thread.is_alive():
        _server_thread.join(timeout=5.0)
        if _server_thread.is_alive():
            log.init.warning("RL API server thread did not stop gracefully")
    
    _server_thread = None
    _server_loop = None
    log.init.info("RL API server thread stopped")