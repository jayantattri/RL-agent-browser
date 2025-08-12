"""Mock API server for testing RL environment when Qutebrowser can't start.

This provides the same API endpoints as the real RL server but with simulated responses.
Useful for testing the training pipeline when Qt platform issues prevent Qutebrowser startup.
"""

import asyncio
import json
import base64
import random
from typing import Dict, List, Any
from aiohttp import web, WSMsgType
import logging


class MockQuteBrowserAPI:
    """Mock Qutebrowser RL API server for testing."""
    
    def __init__(self, port: int = 8888, host: str = "127.0.0.1"):
        self.port = port
        self.host = host
        self.app = None
        self.runner = None
        self.site = None
        self.websockets = []
        
        # Mock state
        self.current_url = "https://example.com"
        self.page_title = "Example Domain"
        self.loading = False
        self.mock_elements = self._generate_mock_elements()
        
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
    def _generate_mock_elements(self) -> List[Dict[str, Any]]:
        """Generate mock DOM elements."""
        elements = [
            {
                "id": 0,
                "tag": "a",
                "text": "More information...",
                "href": "https://www.iana.org/domains/example",
                "bounding_box": [0.1, 0.3, 0.2, 0.05],
                "type": "",
                "name": "",
                "id_attr": "",
                "classes": "link"
            },
            {
                "id": 1,
                "tag": "a", 
                "text": "RFC 2606",
                "href": "https://tools.ietf.org/rfc/rfc2606.txt",
                "bounding_box": [0.1, 0.4, 0.15, 0.05],
                "type": "",
                "name": "",
                "id_attr": "",
                "classes": "link"
            },
            {
                "id": 2,
                "tag": "button",
                "text": "Click me",
                "href": "",
                "bounding_box": [0.5, 0.5, 0.1, 0.08],
                "type": "button",
                "name": "test-button",
                "id_attr": "btn1",
                "classes": "btn primary"
            }
        ]
        
        # Add some random elements
        for i in range(3, 15):
            elements.append({
                "id": i,
                "tag": random.choice(["div", "span", "p", "button", "input"]),
                "text": f"Element {i}",
                "href": "",
                "bounding_box": [
                    random.uniform(0.1, 0.8),
                    random.uniform(0.1, 0.8), 
                    random.uniform(0.05, 0.2),
                    random.uniform(0.03, 0.1)
                ],
                "type": "",
                "name": f"elem_{i}",
                "id_attr": f"element_{i}",
                "classes": "mock-element"
            })
            
        return elements
        
    async def handle_exec(self, request: web.Request) -> web.Response:
        """Handle POST /exec - Mock command execution."""
        try:
            data = await request.json()
            command = data.get('cmd', '').strip()
            element_id = data.get('element_id')
            
            if not command and element_id is None:
                return web.json_response({
                    'error': 'Missing "cmd" parameter or "element_id"'
                }, status=400)
            
            # Simulate command/click execution
            if element_id is not None:
                if 0 <= element_id < len(self.mock_elements):
                    element = self.mock_elements[element_id]
                    
                    # Simulate navigation for certain clicks
                    if element.get('href'):
                        self.current_url = element['href']
                        self.page_title = f"Page: {element['text']}"
                        
                        # Broadcast navigation event
                        await self._broadcast_event({
                            'type': 'url_changed',
                            'url': self.current_url
                        })
                    
                    return web.json_response({
                        'success': True,
                        'message': f'Clicked element {element_id} ({element["tag"]})',
                        'element_id': element_id
                    })
                else:
                    return web.json_response({
                        'success': False,
                        'error': f'Element {element_id} not found'
                    })
            else:
                # Handle commands
                if 'open' in command:
                    url = command.split('open ')[-1].strip()
                    self.current_url = url
                    self.page_title = f"Mock Page: {url}"
                    self.mock_elements = self._generate_mock_elements()
                    
                    await self._broadcast_event({
                        'type': 'load_started',
                        'url': self.current_url
                    })
                    
                    # Simulate loading
                    self.loading = True
                    asyncio.create_task(self._finish_loading())
                    
                elif 'scroll' in command:
                    # Just acknowledge scroll commands
                    pass
                elif 'back' in command:
                    self.current_url = "https://example.com"
                    self.page_title = "Example Domain"
                elif 'forward' in command:
                    pass
                elif 'reload' in command:
                    await self._broadcast_event({
                        'type': 'load_started',
                        'url': self.current_url
                    })
                    self.loading = True
                    asyncio.create_task(self._finish_loading())
                    
                return web.json_response({
                    'success': True,
                    'message': 'Command executed',
                    'command': command
                })
                
        except Exception as e:
            return web.json_response({
                'error': f'Internal server error: {str(e)}'
            }, status=500)
            
    async def _finish_loading(self):
        """Simulate page load completion."""
        await asyncio.sleep(1)  # Simulate loading time
        self.loading = False
        await self._broadcast_event({
            'type': 'load_finished',
            'url': self.current_url
        })
        
    async def handle_dom(self, request: web.Request) -> web.Response:
        """Handle GET /dom - Return mock DOM elements."""
        return web.json_response({
            'elements': self.mock_elements,
            'count': len(self.mock_elements),
            'viewport': {'width': 1200, 'height': 800}
        })
        
    async def handle_screenshot(self, request: web.Request) -> web.Response:
        """Handle GET /screenshot - Return mock screenshot."""
        # Create a tiny mock PNG (1x1 white pixel)
        mock_png = b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\tpHYs\x00\x00\x0b\x13\x00\x00\x0b\x13\x01\x00\x9a\x9c\x18\x00\x00\x00\nIDATx\x9cc\xf8\x0f\x00\x00\x01\x00\x01\x00\x18\xdd\x8d\xb4\x00\x00\x00\x00IEND\xaeB`\x82'
        
        return web.json_response({
            'success': True,
            'screenshot': base64.b64encode(mock_png).decode('utf-8'),
            'format': 'png',
            'encoding': 'base64'
        })
        
    async def handle_state(self, request: web.Request) -> web.Response:
        """Handle GET /state - Return mock page state."""
        return web.json_response({
            'url': self.current_url,
            'title': self.page_title,
            'loading': self.loading
        })
        
    async def handle_websocket(self, request: web.Request) -> web.Response:
        """Handle WebSocket connection for events."""
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        
        self.websockets.append(ws)
        self.logger.info("WebSocket client connected")
        
        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    pass  # Echo or handle client messages
                elif msg.type == WSMsgType.ERROR:
                    self.logger.error(f'WebSocket error: {ws.exception()}')
        except Exception as e:
            self.logger.exception("WebSocket error")
        finally:
            if ws in self.websockets:
                self.websockets.remove(ws)
            self.logger.info("WebSocket client disconnected")
            
        return ws
        
    async def _broadcast_event(self, event_data: Dict[str, Any]) -> None:
        """Broadcast event to WebSocket clients."""
        if not self.websockets:
            return
            
        message_str = json.dumps(event_data)
        disconnected = []
        
        for ws in self.websockets:
            try:
                await ws.send_str(message_str)
            except Exception:
                disconnected.append(ws)
                
        for ws in disconnected:
            if ws in self.websockets:
                self.websockets.remove(ws)
                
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
        
    async def start_server(self) -> None:
        """Start the mock API server."""
        self.app = web.Application()
        
        # Setup routes
        self.app.router.add_post('/exec', self.handle_exec)
        self.app.router.add_get('/dom', self.handle_dom)
        self.app.router.add_get('/screenshot', self.handle_screenshot)
        self.app.router.add_get('/state', self.handle_state)
        self.app.router.add_get('/events', self.handle_websocket)
        self.app.router.add_options('/{path:.*}', self.handle_options)
        
        self.runner = web.AppRunner(self.app)
        await self.runner.setup()
        
        self.site = web.TCPSite(self.runner, self.host, self.port)
        await self.site.start()
        
        self.logger.info(f"Mock Qutebrowser API server started on {self.host}:{self.port}")
        self.logger.info("This is a MOCK server for testing when Qt platform issues prevent Qutebrowser startup")
        
    async def stop_server(self) -> None:
        """Stop the mock API server."""
        for ws in self.websockets.copy():
            if not ws.closed:
                await ws.close()
        self.websockets.clear()
        
        if self.site:
            await self.site.stop()
        if self.runner:
            await self.runner.cleanup()
        self.logger.info("Mock API server stopped")


async def main():
    """Run the mock API server."""
    server = MockQuteBrowserAPI()
    await server.start_server()
    
    print("Mock Qutebrowser RL API running on http://127.0.0.1:8888")
    print("This simulates the real API for testing purposes.")
    print("Press Ctrl+C to stop...")
    
    try:
        while True:
            await asyncio.sleep(1)
    except KeyboardInterrupt:
        print("\nShutting down...")
        await server.stop_server()


if __name__ == "__main__":
    asyncio.run(main())
