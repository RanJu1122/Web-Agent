"""
browser_controller.py - Playwright Browser Automation

Manages browser lifecycle and provides high-level browser control:
- Launch/close browser instances (Chromium)
- Navigate to URLs with configurable wait strategies
- Click elements by CSS selector or XPath
- Type text into input fields
- Press keyboard keys (Enter, Tab, etc.)
- Capture viewport screenshots as PIL images or base64
- Wait for specific conditions or timeouts

Async-first design using Playwright's async API.
Handles browser context, pages, and cleanup.
"""

import asyncio
import base64
from io import BytesIO
from typing import Literal

from PIL import Image
from playwright.async_api import async_playwright, Browser, BrowserContext, Page, Playwright, TimeoutError as PlaywrightTimeout


class BrowserController:
	"""
	Async browser controller using Playwright.

	Usage:
		async with BrowserController() as browser:
			await browser.goto("https://example.com")
			await browser.click("#button")
			screenshot = await browser.screenshot()
	"""

	def __init__(
		self,
		headless: bool = True,
		viewport_width: int = 1280,
		viewport_height: int = 720,
		default_timeout: int = 30000,  # milliseconds
		slow_mo: int = 0,  # milliseconds between actions
		user_data_dir: str = "./browser_profile",
	) -> None:
		"""
		Initialize browser controller configuration.

		Args:
			headless: Run browser in headless mode
			viewport_width: Browser viewport width in pixels
			viewport_height: Browser viewport height in pixels
			default_timeout: Default timeout for operations in milliseconds
			slow_mo: Slow down operations by this amount (useful for debugging)
		"""
		self.headless = headless
		self.viewport_width = viewport_width
		self.viewport_height = viewport_height
		self.default_timeout = default_timeout
		self.slow_mo = slow_mo
		self.user_data_dir = user_data_dir

		# These are initialized in start()
		self._playwright: Playwright | None = None
		self._browser: Browser | None = None
		self._context: BrowserContext | None = None
		self._page: Page | None = None

	async def __aenter__(self) -> "BrowserController":
		"""Async context manager entry - starts the browser."""
		await self.start()
		return self

	async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
		"""Async context manager exit - closes the browser."""
		await self.close()

	async def start(self) -> None:
		"""
		Launch browser and create a new page.

		Initializes Playwright, launches Chromium, creates browser context
		with configured viewport, and opens a new page.
		"""
		assert self._playwright is None, "Browser already started"

		self._playwright = await async_playwright().start()

		self._context = await self._playwright.chromium.launch_persistent_context(
			user_data_dir=self.user_data_dir,
			headless=self.headless,
			slow_mo=self.slow_mo,
			args=[
				"--disable-blink-features=AutomationControlled",
				"--disable-infobars",
				"--disable-dev-shm-usage",
				"--no-sandbox",
				"--disable-blink-features=AutomationControlled",
			],
			user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/142.0.0.0 Safari/537.36",
		)
		self._browser = self._context.browser

		if self._context.pages:
			self._page = self._context.pages[0]
		else:
			self._page = await self._context.new_page()
		await self._page.set_viewport_size({"width": self.viewport_width, "height": self.viewport_height})
		self._page.set_default_timeout(self.default_timeout)

	async def close(self) -> None:
		"""
		Close browser and cleanup resources.

		Closes page, context, browser, and stops Playwright in order.
		Safe to call multiple times.
		"""
		if self._page is not None:
			await self._page.close()
			self._page = None

		if self._context is not None:
			await self._context.close()
			self._context = None

		if self._browser is not None:
			await self._browser.close()
			self._browser = None

		if self._playwright is not None:
			await self._playwright.stop()
			self._playwright = None

	@property
	def page(self) -> Page:
		"""Get the current page, ensuring browser is started."""
		assert self._page is not None, "Browser not started. Call start() or use async context manager."
		return self._page

	async def goto(
		self,
		url: str,
		wait_until: Literal["load", "domcontentloaded", "networkidle", "commit"] = "load",
		timeout: int | None = None,
	) -> dict:
		"""
		Navigate to a URL.

		Args:
			url: Target URL to navigate to
			wait_until: When to consider navigation complete
				- "load": Wait for load event (default)
				- "domcontentloaded": Wait for DOMContentLoaded event
				- "networkidle": Wait until no network connections for 500ms
				- "commit": Wait for response to be received
			timeout: Navigation timeout in milliseconds (None uses default)

		Returns:
			dict with keys: success, url, title, error (if any)
		"""
		try:
			response = await self.page.goto(
				url,
				wait_until=wait_until,
				timeout=timeout or self.default_timeout,
			)

			return {
				"success": True,
				"url": self.page.url,
				"title": await self.page.title(),
				"status": response.status if response else None,
			}
		except PlaywrightTimeout as e:
			return {
				"success": False,
				"url": url,
				"title": None,
				"error": f"Navigation timeout: {str(e)}",
			}
		except Exception as e:
			return {
				"success": False,
				"url": url,
				"title": None,
				"error": f"Navigation failed: {str(e)}",
			}

	async def click(
		self,
		selector: str,
		timeout: int | None = None,
		force: bool = False,
	) -> dict:
		"""
		Click an element by selector.

		Args:
			selector: CSS selector or XPath (XPath must start with //)
			timeout: Operation timeout in milliseconds
			force: Force click even if element is not visible

		Returns:
			dict with keys: success, selector, error (if any)
		"""
		try:
			await self.page.click(
				selector,
				timeout=timeout or self.default_timeout,
				force=force,
			)

			return {
				"success": True,
				"selector": selector,
			}
		except PlaywrightTimeout:
			return {
				"success": False,
				"selector": selector,
				"error": f"Element not found or not clickable: {selector}",
			}
		except Exception as e:
			return {
				"success": False,
				"selector": selector,
				"error": f"Click failed: {str(e)}",
			}

	async def type_text(
		self,
		selector: str,
		text: str,
		delay: int = 50,
		clear_first: bool = True,
		timeout: int | None = None,
	) -> dict:
		"""
		Type text into an input field.

		Args:
			selector: CSS selector or XPath for the input element
			text: Text to type
			delay: Delay between keystrokes in milliseconds
			clear_first: Clear existing text before typing
			timeout: Operation timeout in milliseconds

		Returns:
			dict with keys: success, selector, text, error (if any)
		"""
		try:
			await self.page.wait_for_selector(
				selector,
				state="visible",
				timeout=timeout or self.default_timeout,
			)
			if clear_first:
				await self.page.fill(
					selector,
					"",
					timeout=timeout or self.default_timeout,
				)

			await self.page.type(
				selector,
				text,
				delay=delay,
				timeout=timeout or self.default_timeout,
			)

			return {
				"success": True,
				"selector": selector,
				"text": text,
			}
		except PlaywrightTimeout:
			return {
				"success": False,
				"selector": selector,
				"text": text,
				"error": f"Element not found: {selector}",
			}
		except Exception as e:
			return {
				"success": False,
				"selector": selector,
				"text": text,
				"error": f"Type failed: {str(e)}",
			}

	async def press_key(
		self,
		key: str,
		selector: str | None = None,
		timeout: int | None = None,
	) -> dict:
		"""
		Press a keyboard key.

		Args:
			key: Key to press (e.g., "Enter", "Tab", "Escape", "ArrowDown")
			selector: Optional selector to focus before pressing key
			timeout: Operation timeout in milliseconds

		Returns:
			dict with keys: success, key, error (if any)

		Common keys:
			- "Enter", "Tab", "Escape", "Backspace", "Delete"
			- "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"
			- "Control+a", "Control+c", "Control+v" (key combinations)
		"""
		try:
			if selector:
				await self.page.focus(
					selector,
					timeout=timeout or self.default_timeout,
				)

			await self.page.keyboard.press(key)

			return {
				"success": True,
				"key": key,
				"selector": selector,
			}
		except PlaywrightTimeout:
			return {
				"success": False,
				"key": key,
				"selector": selector,
				"error": f"Failed to focus element: {selector}",
			}
		except Exception as e:
			return {
				"success": False,
				"key": key,
				"selector": selector,
				"error": f"Key press failed: {str(e)}",
			}

	async def wait(self, milliseconds: int) -> dict:
		"""
		Wait for a specified duration.

		Args:
			milliseconds: Duration to wait in milliseconds

		Returns:
			dict with keys: success, waited_ms
		"""
		assert milliseconds >= 0, "Wait time must be non-negative"
		assert milliseconds <= 60000, "Wait time must not exceed 60 seconds"

		await asyncio.sleep(milliseconds / 1000)

		return {
			"success": True,
			"waited_ms": milliseconds,
		}

	async def screenshot(
		self,
		full_page: bool = False,
		quality: int = 80,
		return_format: Literal["pil", "base64", "bytes"] = "pil",
	) -> dict:
		"""
		Capture a screenshot of the current viewport.

		Args:
			full_page: Capture full scrollable page (not just viewport)
			quality: JPEG quality (1-100), only applies to JPEG format
			return_format: Format to return the image
				- "pil": PIL Image object
				- "base64": Base64 encoded string
				- "bytes": Raw bytes

		Returns:
			dict with keys: success, image (in requested format), width, height, error (if any)
		"""
		try:
			screenshot_bytes = await self.page.screenshot(
				type="jpeg",
				quality=quality,
				full_page=full_page,
			)

			# Convert to PIL Image to get dimensions
			image = Image.open(BytesIO(screenshot_bytes))
			width, height = image.size

			if return_format == "pil":
				result_image = image
			elif return_format == "base64":
				result_image = base64.b64encode(screenshot_bytes).decode("utf-8")
			else:  # bytes
				result_image = screenshot_bytes

			return {
				"success": True,
				"image": result_image,
				"width": width,
				"height": height,
			}
		except Exception as e:
			return {
				"success": False,
				"image": None,
				"width": 0,
				"height": 0,
				"error": f"Screenshot failed: {str(e)}",
			}

	async def get_current_url(self) -> str:
		"""Get the current page URL."""
		return self.page.url

	async def get_page_title(self) -> str:
		"""Get the current page title."""
		return await self.page.title()

	async def wait_for_selector(
		self,
		selector: str,
		state: Literal["attached", "detached", "visible", "hidden"] = "visible",
		timeout: int | None = None,
	) -> dict:
		"""
		Wait for an element to reach a specific state.

		Args:
			selector: CSS selector or XPath
			state: Target state to wait for
			timeout: Timeout in milliseconds

		Returns:
			dict with keys: success, selector, state, error (if any)
		"""
		try:
			await self.page.wait_for_selector(
				selector,
				state=state,
				timeout=timeout or self.default_timeout,
			)

			return {
				"success": True,
				"selector": selector,
				"state": state,
			}
		except PlaywrightTimeout:
			return {
				"success": False,
				"selector": selector,
				"state": state,
				"error": f"Timeout waiting for {selector} to be {state}",
			}
		except Exception as e:
			return {
				"success": False,
				"selector": selector,
				"state": state,
				"error": f"Wait failed: {str(e)}",
			}

	async def scroll(
		self,
		direction: Literal["up", "down"] = "down",
		amount: int = 500,
	) -> dict:
		"""
		Scroll the page.

		Args:
			direction: Scroll direction ("up" or "down")
			amount: Scroll amount in pixels

		Returns:
			dict with keys: success, direction, amount
		"""
		try:
			delta = amount if direction == "down" else -amount
			await self.page.mouse.wheel(0, delta)

			# Small delay to let page render
			await asyncio.sleep(0.1)

			return {
				"success": True,
				"direction": direction,
				"amount": amount,
			}
		except Exception as e:
			return {
				"success": False,
				"direction": direction,
				"amount": amount,
				"error": f"Scroll failed: {str(e)}",
			}

	async def get_element_text(
		self,
		selector: str,
		timeout: int | None = None,
	) -> dict:
		"""
		Get text content of an element.

		Args:
			selector: CSS selector or XPath
			timeout: Timeout in milliseconds

		Returns:
			dict with keys: success, selector, text, error (if any)
		"""
		try:
			text = await self.page.text_content(
				selector,
				timeout=timeout or self.default_timeout,
			)

			return {
				"success": True,
				"selector": selector,
				"text": text or "",
			}
		except PlaywrightTimeout:
			return {
				"success": False,
				"selector": selector,
				"text": "",
				"error": f"Element not found: {selector}",
			}
		except Exception as e:
			return {
				"success": False,
				"selector": selector,
				"text": "",
				"error": f"Failed to get text: {str(e)}",
			}

	async def evaluate_javascript(self, script: str) -> dict:
		"""
		Execute JavaScript in the page context.

		Args:
			script: JavaScript code to execute

		Returns:
			dict with keys: success, result, error (if any)
		"""
		try:
			result = await self.page.evaluate(script)

			return {
				"success": True,
				"result": result,
			}
		except Exception as e:
			return {
				"success": False,
				"result": None,
				"error": f"JavaScript execution failed: {str(e)}",
			}


# Convenience function for quick browser operations
async def create_browser(
	headless: bool = True,
	viewport_width: int = 1280,
	viewport_height: int = 720,
) -> BrowserController:
	"""
	Create and start a browser controller.

	Note: Remember to call close() when done, or use async context manager.

	Args:
		headless: Run browser in headless mode
		viewport_width: Viewport width
		viewport_height: Viewport height

	Returns:
		Started BrowserController instance
	"""
	controller = BrowserController(
		headless=headless,
		viewport_width=viewport_width,
		viewport_height=viewport_height,
	)
	await controller.start()
	return controller
