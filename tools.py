"""
tools.py - Enhanced Tool Registry and Execution

Combines the strengths of tools.py and service.py to build a robust tool system:
- Structured selectors: supports both text and css types
- Comprehensive parameter validation
- Browser control: goto, click, type, press, wait, scroll, forward, back
- Information retrieval: screenshot, dom_summary, extract_text
- File operations: download_pdf, pdf_extract_text, pdf_extract_images, save_image, write_text
- Advanced operations: click_by_coordinates, ocr (integrates PaddleOCR)
- Task control: done
"""

from __future__ import annotations

import asyncio
import base64
import re
from pathlib import Path
from typing import Any, Callable, Dict
from urllib.parse import urlparse
from urllib.request import urlretrieve

from browser_controller import BrowserController
from dom_extractor import DOMExtractor
from models import ToolCall, ToolResult
from pdf_utils import extract_images, extract_text, extract_specific_images
# Import the OCR module
from ocr_tools import ocr_image, ocr_pdf


class ToolExecutor:
	"""
	Register and execute tools for the Agent.
	Uses structured selectors and comprehensive parameter validation.
	"""

	def __init__(
		self,
		browser: BrowserController,
		artifacts_dir: str | Path,
		dom_extractor: DOMExtractor | None = None,
		vllm_wrapper = None,
		current_task: str = "",
	) -> None:
		self.browser = browser
		self.artifacts_dir = Path(artifacts_dir)
		self.artifacts_dir.mkdir(parents=True, exist_ok=True)
		self.dom_extractor = dom_extractor or DOMExtractor()
		self.vllm_wrapper = vllm_wrapper
		self.current_task = current_task

		# tool registry: name -> callable
		self._registry: Dict[str, Callable[[Dict[str, Any]], Any]] = {
			# Browser navigation
			"goto": self._t_goto,
			"forward": self._t_forward,
			"back": self._t_back,
			# Element interaction
			"click": self._t_click,
			"click_by_coordinates": self._t_click_by_coordinates,
			"type": self._t_type,
			"press": self._t_press,
			# Page control
			"wait": self._t_wait,
			"scroll": self._t_scroll,
			# Information extraction
			"screenshot": self._t_screenshot,
			"dom_summary": self._t_dom_summary,
			"extract_text": self._t_extract_text,
			# PDF operations
			"download_pdf": self._t_download_pdf,
			"pdf_extract_text": self._t_pdf_extract_text,
			"pdf_extract_images": self._t_pdf_extract_images,
			# File operations
			"save_image": self._t_save_image,
			"write_text": self._t_write_text,
			# Advanced
			"ocr": self._t_ocr,
			"interpret_image": self._t_interpret_image,
			# Task control
			"done": self._t_done,
		}

	def get_tool_descriptions(self) -> str:
		"""
		Return a compact description list for the LLM prompt.
		"""
		descriptions = {
			"goto": "Navigate to URL. params: url (string), wait_until=load|domcontentloaded|networkidle",
			"forward": "Go forward in browser history. params: steps=1 (int)",
			"back": "Go back in browser history. params: steps=1 (int)",
			"click": "Click element. PREFER text selector for buttons/links. params: selector={type:'text'|'css', value:string}, force=false",
			"click_by_coordinates": "Click by coordinates. params: x (int), y (int)",
			"type": "Type text into element (auto-clicks to activate). PREFER text selector for search boxes. params: selector={type:'text'|'css', value:string}, text (string), delay_ms=50, clear_first=true",
			"press": "Press keyboard key. params: key (string, e.g. 'Enter','Tab'), selector={type,value}?",
			"wait": "Sleep for milliseconds. params: ms (int, 0-60000)",
			"scroll": "Scroll page. params: direction='up'|'down', amount_px=500",
			"screenshot": "Capture screenshot. params: full_page=false, label='screenshot'",
			"dom_summary": "Get compact DOM summary of interactive elements. params: none",
			"extract_text": "Extract text from element. params: selector={type,value}",
			"download_pdf": "Download PDF from URL. Returns 'filename' in result for use in pdf_extract_* tools. params: url (string), filename? (string)",
			"pdf_extract_text": "Extract text from PDF (standard). params: path (string or filename from download_pdf)",
			"pdf_extract_images": "Extract images from PDF. Returns list of image paths. params: path (string or filename from download_pdf)",
			"save_image": "Save base64 image. params: base64 (string), path (string)",
			"write_text": "Write text to file. params: path (string), content (string)",
			"ocr": "OCR text from image or PDF (use if pdf_extract_text fails). params: path (string), max_pages? (int, default all)",
			"interpret_image": "Use VLLM to analyze image content and answer questions. Returns detailed description. params: path (string, relative to artifacts dir), question? (string, optional custom question)",
			"done": "Mark task complete. params: summary (string), attachments? (list)",
		}
		return "\n".join([f"{k}: {v}" for k, v in descriptions.items()])

	async def execute(self, tool_call: ToolCall) -> ToolResult:
		"""
		Execute tool by name with given parameters.
		Includes parameter validation before execution.
		"""
		name = (tool_call.tool_name or "").lower()
		params = tool_call.parameters or {}

		if name not in self._registry:
			return ToolResult(success=False, tool_name=name, error=f"Unknown tool: {name}", data={})

		# Validate parameters
		try:
			self._validate_params(name, params)
		except ValueError as e:
			return ToolResult(success=False, tool_name=name, error=f"Parameter validation failed: {str(e)}", data={})

		# Execute tool
		try:
			result: ToolResult = await self._registry[name](params)  # type: ignore[arg-type]
			return result
		except Exception as e:
			return ToolResult(success=False, tool_name=name, error=f"Execution failed: {str(e)}", data={})

	# === Parameter Validation ==================================================

	def _validate_params(self, tool_name: str, params: Dict[str, Any]) -> None:
		"""Validate parameters for a given tool."""
		validators = {
			"goto": self._validate_goto,
			"forward": self._validate_forward,
			"back": self._validate_back,
			"click": self._validate_click,
			"click_by_coordinates": self._validate_click_by_coordinates,
			"type": self._validate_type,
			"press": self._validate_press,
			"wait": self._validate_wait,
			"scroll": self._validate_scroll,
			"screenshot": self._validate_screenshot,
			"extract_text": self._validate_extract_text,
			"download_pdf": self._validate_download_pdf,
			"pdf_extract_text": self._validate_pdf_path,
			"pdf_extract_images": self._validate_pdf_path,
			"save_image": self._validate_save_image,
			"write_text": self._validate_write_text,
			"ocr": self._validate_ocr,
			"interpret_image": self._validate_interpret_image,
		}

		validator = validators.get(tool_name)
		if validator:
			validator(params)

	def _validate_selector(self, selector: Any) -> None:
		"""Validate selector format: {type: 'text'|'css', value: string}"""
		if not isinstance(selector, dict):
			raise ValueError("selector must be an object with 'type' and 'value' keys")
		if "type" not in selector or selector["type"] not in ["text", "css"]:
			raise ValueError("selector.type must be 'text' or 'css'")
		if "value" not in selector or not isinstance(selector["value"], str):
			raise ValueError("selector.value must be a non-empty string")

	def _validate_goto(self, params: Dict[str, Any]) -> None:
		if "url" not in params:
			raise ValueError("Missing required parameter 'url'")
		if not isinstance(params["url"], str) or not params["url"].strip():
			raise ValueError("Parameter 'url' must be a non-empty string")

	def _validate_forward(self, params: Dict[str, Any]) -> None:
		steps = params.get("steps", 1)
		if not isinstance(steps, int) or steps < 1:
			raise ValueError("Parameter 'steps' must be a positive integer")

	def _validate_back(self, params: Dict[str, Any]) -> None:
		steps = params.get("steps", 1)
		if not isinstance(steps, int) or steps < 1:
			raise ValueError("Parameter 'steps' must be a positive integer")

	def _validate_click(self, params: Dict[str, Any]) -> None:
		if "selector" not in params:
			raise ValueError("Missing required parameter 'selector'")
		self._validate_selector(params["selector"])

	def _validate_click_by_coordinates(self, params: Dict[str, Any]) -> None:
		if "x" not in params or "y" not in params:
			raise ValueError("Missing required parameters 'x' and 'y'")
		if not isinstance(params["x"], (int, float)) or not isinstance(params["y"], (int, float)):
			raise ValueError("Parameters 'x' and 'y' must be numbers")

	def _validate_type(self, params: Dict[str, Any]) -> None:
		if "selector" not in params:
			raise ValueError("Missing required parameter 'selector'")
		self._validate_selector(params["selector"])
		if "text" not in params:
			raise ValueError("Missing required parameter 'text'")
		if not isinstance(params["text"], str):
			raise ValueError("Parameter 'text' must be a string")

	def _validate_press(self, params: Dict[str, Any]) -> None:
		if "key" not in params:
			raise ValueError("Missing required parameter 'key'")
		if not isinstance(params["key"], str) or not params["key"].strip():
			raise ValueError("Parameter 'key' must be a non-empty string")
		if "selector" in params and params["selector"] is not None:
			self._validate_selector(params["selector"])

	def _validate_wait(self, params: Dict[str, Any]) -> None:
		ms = params.get("ms", 1000)
		if not isinstance(ms, int) or ms < 0 or ms > 60000:
			raise ValueError("Parameter 'ms' must be an integer between 0 and 60000")

	def _validate_scroll(self, params: Dict[str, Any]) -> None:
		direction = params.get("direction", "down")
		if direction not in ["up", "down"]:
			raise ValueError("Parameter 'direction' must be 'up' or 'down'")

	def _validate_screenshot(self, params: Dict[str, Any]) -> None:
		if "full_page" in params and not isinstance(params["full_page"], bool):
			raise ValueError("Parameter 'full_page' must be a boolean")

	def _validate_extract_text(self, params: Dict[str, Any]) -> None:
		if "selector" not in params:
			raise ValueError("Missing required parameter 'selector'")
		self._validate_selector(params["selector"])

	def _validate_download_pdf(self, params: Dict[str, Any]) -> None:
		if "url" not in params:
			raise ValueError("Missing required parameter 'url'")
		if not isinstance(params["url"], str) or not params["url"].strip():
			raise ValueError("Parameter 'url' must be a non-empty string")

	def _validate_pdf_path(self, params: Dict[str, Any]) -> None:
		if "path" not in params:
			raise ValueError("Missing required parameter 'path'")
		if not isinstance(params["path"], str) or not params["path"].strip():
			raise ValueError("Parameter 'path' must be a non-empty string")

	def _validate_save_image(self, params: Dict[str, Any]) -> None:
		if "base64" not in params and "image" not in params:
			raise ValueError("Missing required parameter 'base64' or 'image'")
		if "path" not in params:
			raise ValueError("Missing required parameter 'path'")

	def _validate_write_text(self, params: Dict[str, Any]) -> None:
		if "path" not in params:
			raise ValueError("Missing required parameter 'path'")
		if "content" not in params and "text" not in params:
			raise ValueError("Missing required parameter 'content' or 'text'")

	def _validate_ocr(self, params: Dict[str, Any]) -> None:
		if "path" not in params:
			raise ValueError("Missing required parameter 'path'")
		if not isinstance(params["path"], str) or not params["path"].strip():
			raise ValueError("Parameter 'path' must be a non-empty string")
		if "max_pages" in params:
			if not isinstance(params["max_pages"], int) or params["max_pages"] < 1:
				raise ValueError("Parameter 'max_pages' must be a positive integer")

	def _validate_interpret_image(self, params: Dict[str, Any]) -> None:
		if "path" not in params:
			raise ValueError("Missing required parameter 'path'")
		if not isinstance(params["path"], str) or not params["path"].strip():
			raise ValueError("Parameter 'path' must be a non-empty string")
		if "question" in params and not isinstance(params["question"], str):
			raise ValueError("Parameter 'question' must be a string")

	# === Selector Parsing ======================================================

	async def _get_element_by_selector(self, selector: Dict[str, str]) -> str:
		"""
		Parse structured selector and return a Playwright-compatible selector string.

		Args:
			selector: {"type": "text" | "css", "value": "..."}

		Returns:
			Playwright selector string
		"""
		sel_type = selector["type"]
		sel_value = selector["value"]

		if sel_type == "css":
			return sel_value
		elif sel_type == "text":
			# Use Playwright's text selector with regex for partial match
			# Escape special regex characters in the text
			escaped = re.escape(sel_value)
			return f"text=/{escaped}/i"  # Case-insensitive partial match
		else:
			raise ValueError(f"Unknown selector type: {sel_type}")

	# === Tool implementations ==================================================

	async def _t_goto(self, params: Dict[str, Any]) -> ToolResult:
		"""Navigate to a URL."""
		url = str(params["url"]).strip()
		wait_until = str(params.get("wait_until", "load"))
		resp = await self.browser.goto(url, wait_until=wait_until or "load")
		if resp.get("success"):
			return ToolResult(success=True, tool_name="goto", data={"url": resp.get("url"), "title": resp.get("title")})
		return ToolResult(success=False, tool_name="goto", error=resp.get("error", "Navigation failed"), data=resp)

	async def _t_forward(self, params: Dict[str, Any]) -> ToolResult:
		"""Go forward in browser history."""
		steps = params.get("steps", 1)
		try:
			for _ in range(steps):
				await self.browser.page.go_forward()
			return ToolResult(success=True, tool_name="forward", data={"steps": steps})
		except Exception as e:
			return ToolResult(success=False, tool_name="forward", error=str(e), data={})

	async def _t_back(self, params: Dict[str, Any]) -> ToolResult:
		"""Go back in browser history."""
		steps = params.get("steps", 1)
		try:
			for _ in range(steps):
				await self.browser.page.go_back()
			return ToolResult(success=True, tool_name="back", data={"steps": steps})
		except Exception as e:
			return ToolResult(success=False, tool_name="back", error=str(e), data={})

	async def _t_click(self, params: Dict[str, Any]) -> ToolResult:
		"""Click element by structured selector."""
		selector_obj = params["selector"]
		selector = await self._get_element_by_selector(selector_obj)
		force = bool(params.get("force", False))

		resp = await self.browser.click(selector, force=force)
		if resp.get("success"):
			return ToolResult(success=True, tool_name="click", data={"selector": selector_obj})
		return ToolResult(success=False, tool_name="click", error=resp.get("error", "Click failed"), data=resp)

	async def _t_click_by_coordinates(self, params: Dict[str, Any]) -> ToolResult:
		"""Click by pixel coordinates."""
		x = float(params["x"])
		y = float(params["y"])
		try:
			await self.browser.page.mouse.click(x, y)
			return ToolResult(success=True, tool_name="click_by_coordinates", data={"x": x, "y": y})
		except Exception as e:
			return ToolResult(success=False, tool_name="click_by_coordinates", error=str(e), data={})

	async def _t_type(self, params: Dict[str, Any]) -> ToolResult:
		"""Type text into element. Clicks element first to activate it."""
		selector_obj = params["selector"]
		selector = await self._get_element_by_selector(selector_obj)
		text = str(params["text"])
		delay = int(params.get("delay_ms", 50))
		clear_first = bool(params.get("clear_first", True))

		# Click element first to activate/focus it (important for dynamic inputs like Google search)
		try:
			click_resp = await self.browser.click(selector, force=False)
			if not click_resp.get("success"):
				# If click fails, try to continue anyway - some elements don't need clicking
				pass
			# Small wait for input to activate
			await asyncio.sleep(0.2)
		except Exception:
			# If click fails, continue anyway
			pass

		resp = await self.browser.type_text(selector, text, delay=delay, clear_first=clear_first)
		if resp.get("success"):
			return ToolResult(success=True, tool_name="type", data={"selector": selector_obj, "text": text})
		return ToolResult(success=False, tool_name="type", error=resp.get("error", "Type failed"), data=resp)

	async def _t_press(self, params: Dict[str, Any]) -> ToolResult:
		"""Press keyboard key."""
		key = str(params["key"]).strip()
		selector = None
		if "selector" in params and params["selector"] is not None:
			selector_obj = params["selector"]
			selector = await self._get_element_by_selector(selector_obj)

		resp = await self.browser.press_key(key, selector=selector)
		if resp.get("success"):
			return ToolResult(success=True, tool_name="press", data={"key": key, "selector": params.get("selector")})
		return ToolResult(success=False, tool_name="press", error=resp.get("error", "Press failed"), data=resp)

	async def _t_wait(self, params: Dict[str, Any]) -> ToolResult:
		"""Sleep for specified milliseconds."""
		ms = int(params.get("ms", 1000))
		resp = await self.browser.wait(ms)
		return ToolResult(success=True, tool_name="wait", data=resp)

	async def _t_scroll(self, params: Dict[str, Any]) -> ToolResult:
		"""Scroll the page."""
		direction = str(params.get("direction", "down"))
		amount = int(params.get("amount_px", 500))
		resp = await self.browser.scroll(direction=direction, amount=amount)
		if resp.get("success"):
			return ToolResult(success=True, tool_name="scroll", data=resp)
		return ToolResult(success=False, tool_name="scroll", error=resp.get("error", "Scroll failed"), data=resp)

	async def _t_screenshot(self, params: Dict[str, Any]) -> ToolResult:
		"""Capture screenshot."""
		full_page = bool(params.get("full_page", False))
		label = str(params.get("label", "")).strip() or "screenshot"
		resp = await self.browser.screenshot(full_page=full_page, return_format="base64")
		if not resp.get("success"):
			return ToolResult(success=False, tool_name="screenshot", error=resp.get("error", "Screenshot failed"), data=resp)
		b64: str = resp["image"]
		path = self.artifacts_dir / f"{label}.jpg"
		path.write_bytes(base64.b64decode(b64))
		return ToolResult(
			success=True,
			tool_name="screenshot",
			data={"path": str(path), "width": resp.get("width"), "height": resp.get("height"), "base64": b64},
		)

	async def _t_dom_summary(self, _: Dict[str, Any]) -> ToolResult:
		"""Get DOM summary of interactive elements."""
		summary = await self.dom_extractor.extract(self.browser.page)
		return ToolResult(success=True, tool_name="dom_summary", data={"dom_summary": summary})

	async def _t_extract_text(self, params: Dict[str, Any]) -> ToolResult:
		"""Extract text content from an element."""
		selector_obj = params["selector"]
		selector = await self._get_element_by_selector(selector_obj)

		resp = await self.browser.get_element_text(selector)
		if resp.get("success"):
			return ToolResult(success=True, tool_name="extract_text", data={"text": resp.get("text", ""), "selector": selector_obj})
		return ToolResult(success=False, tool_name="extract_text", error=resp.get("error", "Text extraction failed"), data=resp)

	async def _t_download_pdf(self, params: Dict[str, Any]) -> ToolResult:
		"""Download PDF from URL."""
		url = str(params["url"]).strip()
		filename = str(params.get("filename") or Path(urlparse(url).path).name or "downloaded.pdf")
		if not filename.lower().endswith(".pdf"):
			filename += ".pdf"
		out_path = self.artifacts_dir / filename
		try:
			await asyncio.to_thread(urlretrieve, url, out_path)
			# Return both absolute path and filename for easy follow-up operations
			return ToolResult(success=True, tool_name="download_pdf", data={
				"path": str(out_path),
				"filename": filename,  # LLM can use this for subsequent operations
				"message": f"Downloaded to {filename}"
			})
		except Exception as e:
			return ToolResult(success=False, tool_name="download_pdf", error=str(e), data={})

	async def _t_pdf_extract_text(self, params: Dict[str, Any]) -> ToolResult:
		"""Extract text from PDF file."""
		path_str = str(params["path"]).strip()

		# Try to resolve path: if relative, look in artifacts_dir
		path = Path(path_str)
		if not path.is_absolute():
			path = self.artifacts_dir / path_str

		try:
			text = await asyncio.to_thread(extract_text, str(path))
			return ToolResult(success=True, tool_name="pdf_extract_text", data={"text": text})
		except Exception as e:
			return ToolResult(success=False, tool_name="pdf_extract_text", error=str(e), data={})

	async def _t_pdf_extract_images(self, params: Dict[str, Any]) -> ToolResult:
		"""Extract embedded images from PDF."""
		path_str = str(params["path"]).strip()

		# Try to resolve path: if relative, look in artifacts_dir
		path = Path(path_str)
		if not path.is_absolute():
			path = self.artifacts_dir / path_str

		out_dir = self.artifacts_dir / "pdf_images"
		try:
			images = await asyncio.to_thread(extract_specific_images, str(path), out_dir)

			# Convert absolute paths to relative paths (relative to artifacts_dir)
			# so they can be used directly in interpret_image tool
			for img in images:
				img_path = Path(img["path"])
				try:
					# Get path relative to artifacts_dir
					rel_path = img_path.relative_to(self.artifacts_dir)
					img["path"] = str(rel_path)
				except ValueError:
					# If path is not under artifacts_dir, keep absolute path
					pass

			return ToolResult(success=True, tool_name="pdf_extract_images", data={"images": images})
		except Exception as e:
			return ToolResult(success=False, tool_name="pdf_extract_images", error=str(e), data={})

	async def _t_save_image(self, params: Dict[str, Any]) -> ToolResult:
		"""Save base64 encoded image to file."""
		b64 = params.get("base64") or params.get("image")
		path = params["path"]
		if not isinstance(b64, str) or not isinstance(path, str):
			return ToolResult(success=False, tool_name="save_image", error="base64 and path required", data={})
		out_path = self.artifacts_dir / path
		out_path.parent.mkdir(parents=True, exist_ok=True)
		try:
			out_path.write_bytes(base64.b64decode(b64))
			return ToolResult(success=True, tool_name="save_image", data={"path": str(out_path)})
		except Exception as e:
			return ToolResult(success=False, tool_name="save_image", error=str(e), data={})

	async def _t_write_text(self, params: Dict[str, Any]) -> ToolResult:
		"""Write text content to file."""
		path = params["path"]
		content = params.get("content") or params.get("text")
		if not isinstance(path, str) or content is None:
			return ToolResult(success=False, tool_name="write_text", error="path and content required", data={})
		out_path = self.artifacts_dir / path
		out_path.parent.mkdir(parents=True, exist_ok=True)
		try:
			out_path.write_text(str(content), encoding="utf-8")
			return ToolResult(success=True, tool_name="write_text", data={"path": str(out_path)})
		except Exception as e:
			return ToolResult(success=False, tool_name="write_text", error=str(e), data={})

	async def _t_ocr(self, params: Dict[str, Any]) -> ToolResult:
		"""OCR text extraction from image or PDF."""
		path_str = str(params["path"]).strip()
		file_path = Path(path_str)
		# 处理相对路径
		if not file_path.is_absolute():
			file_path = self.artifacts_dir / path_str
		
		if not file_path.exists():
			return ToolResult(success=False, tool_name="ocr", error=f"File not found: {file_path}", data={})

		file_ext = file_path.suffix.lower()
		
		try:
			# 1. 执行 OCR
			if file_ext == '.pdf':
				max_pages = params.get("max_pages")
				if max_pages is not None:
					max_pages = int(max_pages)
				result = await asyncio.to_thread(ocr_pdf, str(file_path), max_pages)
			elif file_ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif']:
				result = await asyncio.to_thread(ocr_image, str(file_path))
			else:
				return ToolResult(success=False, tool_name="ocr", error=f"Unsupported file type: {file_ext}", data={})
			
			if result["success"]:
				# ==========================================
				# 新增功能：自动保存 OCR 结果到 TXT 文件
				# ==========================================
				text_content = result["text"]
				# 生成 txt 文件名 (例如: document.pdf -> document_ocr.txt)
				txt_filename = file_path.stem + "_ocr.txt"
				txt_path = file_path.parent / txt_filename
				
				# 写入文件
				txt_path.write_text(text_content, encoding="utf-8")
				print(f"   [System] OCR result saved to: {txt_path.name}")
				# ==========================================

				return ToolResult(success=True, tool_name="ocr", data={
					"text": text_content, # 依然返回给 AI
					"path": str(file_path),
					"saved_txt_path": str(txt_path), # 告诉 AI 文件存哪儿了
					"pages_processed": result.get("pages_processed", 1)
				})
			else:
				return ToolResult(success=False, tool_name="ocr", error=result.get("error", "OCR failed"), data={})
		except Exception as e:
			return ToolResult(success=False, tool_name="ocr", error=str(e), data={})

	async def _t_interpret_image(self, params: Dict[str, Any]) -> ToolResult:
		"""Use VLLM to analyze and describe image content."""
		path_str = str(params["path"]).strip()
		file_path = Path(path_str)

		# Handle relative paths
		if not file_path.is_absolute():
			file_path = self.artifacts_dir / path_str

		if not file_path.exists():
			return ToolResult(success=False, tool_name="interpret_image", error=f"File not found: {file_path}", data={})

		# Check if VLLM wrapper is available
		if self.vllm_wrapper is None:
			return ToolResult(success=False, tool_name="interpret_image", error="VLLM wrapper not available", data={})

		# Build question with task context
		# Get base question (custom or default)
		if "question" in params:
			base_question = params["question"]
		else:
			base_question = "Describe this image in detail, including all visible elements, text, charts, diagrams, and figures. If this is a figure from a paper, explain its purpose and key findings."

		# ALWAYS add task context if available (even for custom questions)
		if self.current_task and self.current_task.strip():
			# Extract image information from path
			image_info = f"Image path: {path_str}"
			if "figure" in path_str.lower() or "fig" in path_str.lower():
				image_info += " (appears to be a figure from a paper)"
			elif "page" in path_str.lower():
				# Extract page number if available
				page_match = re.search(r'page(\d+)', path_str.lower())
				if page_match:
					image_info += f" (extracted from page {page_match.group(1)})"

			# Wrap question with task context
			question = f"""Context: You are working on the following task: '{self.current_task}'

Current step: Analyzing an extracted image to answer the task requirements.
{image_info}

Question: {base_question}"""
		else:
			# No task context available, use base question only
			question = base_question

		try:
			# Load image
			from PIL import Image
			image = Image.open(file_path)

			# Call VLLM to analyze
			description = await self.vllm_wrapper.analyze_image(image, question)

			# Save description to text file
			txt_filename = file_path.stem + "_description.txt"
			txt_path = file_path.parent / txt_filename
			txt_path.write_text(description, encoding="utf-8")

			return ToolResult(success=True, tool_name="interpret_image", data={
				"description": description,
				"image_path": str(file_path),
				"saved_description_path": str(txt_path)
			})
		except Exception as e:
			return ToolResult(success=False, tool_name="interpret_image", error=str(e), data={})

	async def _t_done(self, params: Dict[str, Any]) -> ToolResult:
		"""Mark task as complete."""
		summary = params.get("summary") or params.get("result") or ""
		attachments = params.get("attachments", [])
		data = {"summary": summary, "attachments": attachments}
		return ToolResult(success=True, tool_name="done", data=data)
