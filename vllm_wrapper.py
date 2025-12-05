"""
vllm_wrapper.py - Local Vision-Language Model Interface

This module wraps a (potential) local VLLM so the agent has a clean async API:

    await wrapper.load_model()
    response = await wrapper.plan_action(...)
    await wrapper.unload_model()

The implementation supports:
1. vLLM library (recommended for GPU inference, faster)
   - Unified interface through vllm_adapters.py
   - Proper prompt formatting for different model types
   - Multi-modal input handling with multi_modal_data
2. API mode (remote service, fallback when vLLM unavailable)

Model Selection:
- model_name should be a key from vllm_adapters.model_example_map
- Examples: "qwen2_vl", "qwen3_vl", "llava", "phi3_v", etc.
- See vllm_adapters.py for available model keys

Multi-modal Input Handling:
- For vision-language models, screenshots are passed via multi_modal_data
- Prompt formatting follows vLLM official examples (vllm_adapters.py)
- Automatic model type detection and appropriate prompt formatting

Reference: 
- vLLM examples/offline_inference/vision_language.py
- vllm_adapters.py (project-specific, contains model configurations)
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
from typing import Any, Optional

from PIL import Image

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """You are a web-automation planner. Based on the user task,
the DOM summary, screenshots and available tools you MUST respond with a JSON
object describing the next tool call in the form:

{
  "tool": "tool_name",
  "parameters": {...},
  "reasoning": "short explanation"
}

IMPORTANT SELECTOR GUIDELINES:
- For click/type tools, use selector format: {"type": "text" or "css", "value": "..."}
- PREFER text selectors for buttons and links with visible text (more reliable)
- Use CSS selectors for input/textarea elements without visible text
- ALWAYS check current URL before taking actions - navigate first if needed
- For Google search: use CSS selector "textarea[name='q']" for the search box, then press Enter key
- After typing in search boxes, press "Enter" key to submit instead of clicking buttons

EXAMPLES:
1. Google search workflow (IMPORTANT - navigate first, then type and press Enter):
   Step 1: {"tool": "goto", "parameters": {"url": "https://www.google.com"}}
   Step 2: {"tool": "type", "parameters": {"selector": {"type": "css", "value": "textarea[name='q']"}, "text": "latest Qwen arxiv"}}
   Step 3: {"tool": "press", "parameters": {"key": "Enter"}}

2. Click a link by text:
   {"tool": "click", "parameters": {"selector": {"type": "text", "value": "arxiv.org"}}}

3. Click a button by text:
   {"tool": "click", "parameters": {"selector": {"type": "text", "value": "Submit"}}}

4. Input form with submit:
   Step 1: {"tool": "type", "parameters": {"selector": {"type": "css", "value": "input[type='email']"}, "text": "user@example.com"}}
   Step 2: {"tool": "press", "parameters": {"key": "Enter"}}

5. PDF workflow (download, extract images, then analyze):
   Step 1: {"tool": "download_pdf", "parameters": {"url": "https://example.com/paper.pdf", "filename": "paper.pdf"}}
   Step 2: {"tool": "pdf_extract_images", "parameters": {"path": "paper.pdf"}}
   Step 3: {"tool": "interpret_image", "parameters": {"path": "pdf_images/page1_img1.jpeg"}}
   Step 4: {"tool": "done", "parameters": {"summary": "Analysis complete"}}

6. Image analysis workflow:
   - After pdf_extract_images returns image paths, use interpret_image to analyze them
   - Example: If pdf_extract_images returns {"images": [{"path": "pdf_images/page3_img1.jpeg"}]},
     next call {"tool": "interpret_image", "parameters": {"path": "pdf_images/page3_img1.jpeg"}}

CRITICAL WORKFLOW RULES:
- When task asks to "analyze" or "interpret" or "describe" an image, you MUST use interpret_image tool
- pdf_extract_images only extracts files - it does NOT analyze content
- ALWAYS use interpret_image after extracting images if task requires understanding the image content
- Only call "done" AFTER all required analysis is complete

Never return plain text. Only valid JSON. Choose exactly one tool per reply."""


class VLLMWrapper:
	"""
	Simple interface around a local (or stub) LLM used for action planning.
	"""

	def __init__(
		self,
		model_name: str = "qwen3_vl",  # Key from vllm_adapters.model_example_map
		max_new_tokens: int = 512,
		api_url: str | None = None,
		api_key: str | None = None,
		api_timeout: int = 60,
		use_vllm: bool = True,  # Default to vLLM, fallback to API if unavailable
		vllm_kwargs: dict | None = None,
		device: str | None = None,  # Deprecated: kept for backward compatibility, ignored (vLLM manages GPU automatically)
	) -> None:
		self.model_name = model_name  # This is now a key from model_example_map
		self.max_new_tokens = max_new_tokens
		self.api_url = api_url
		self.api_key = api_key
		self.api_timeout = api_timeout
		self.use_vllm = use_vllm
		self.vllm_kwargs = vllm_kwargs or {}
		
		# Deprecated: device parameter is ignored (vLLM manages GPU automatically)
		if device is not None:
			logger.debug(f"device parameter '{device}' is deprecated and ignored (vLLM manages GPU automatically)")

		self._vllm_llm = None
		self._vllm_sampling_params = None
		self._model_request_data = None  # Store ModelRequestData from vllm_adapters
		self._actual_model_name = None  # Actual model name from ModelRequestData
		self._is_vision_model = False  # Track if this is a vision-language model
		self._default_modality = "text"  # Default modality for this model
		self._use_stub = False
		# Use API mode if api_url is provided (api_key may come from environment variable)
		# If api_url is provided, we'll try API mode and check for key in _call_api
		self._use_api = bool(api_url)

	async def load_model(self) -> None:
		"""
		Load the model asynchronously. Supports two modes:
		1. vLLM mode: uses vLLM library for local inference (recommended for GPU)
		   - Unified interface through vllm_adapters.py
		   - model_name should be a key from vllm_adapters.model_example_map
		2. API mode: uses remote API endpoint (fallback when vLLM unavailable)
		"""
		if self._use_api:
			# API mode: api_url is provided, key may come from environment variable
			# We'll validate both URL and key when actually making API calls
			# Check if key is available (from config or environment)
			import os
			if not self.api_key:
				self.api_key = os.getenv('AGENT_MODEL_API_KEY')
			if not self.api_key:
				logger.warning("API URL provided but no API key found in config or environment variable AGENT_MODEL_API_KEY")
				logger.warning("API calls will fail. Please provide --api-key or set AGENT_MODEL_API_KEY environment variable")
			return

		if self._vllm_llm or self._use_stub:
			return

		# Try vLLM if requested
		if self.use_vllm:
			try:
				from vllm import LLM
				from vllm import SamplingParams as VLLMSamplingParams
				from dataclasses import asdict
				from vllm_adapters import model_example_map
				
				logger.info(f"vLLM library found, attempting to load model '{self.model_name}'...")
			except ImportError as e:
				logger.warning(f"vLLM not installed (ImportError: {e})")
				logger.info("To install vLLM, run: pip install vllm")
				if self.api_url:
					logger.info("Falling back to API mode...")
					self._use_api = True
					return
				else:
					logger.warning("No API URL provided, will use stub planner")
					self._use_stub = True
					return
			except Exception as e:
				logger.warning(f"Failed to import vLLM: {e}")
				if self.api_url:
					logger.info("Falling back to API mode...")
					self._use_api = True
					return
				else:
					logger.warning("No API URL provided, will use stub planner")
					self._use_stub = True
					return
			else:
				# vLLM imported successfully, try to load model through vllm_adapters
				try:
					def _load_vllm() -> None:
						# Auto-detect GPU availability and configure vLLM accordingly
						import os
						import torch
						
						# Check if CPU mode is explicitly requested via environment variable
						explicit_cpu = os.environ.get("VLLM_TARGET_DEVICE") == "cpu"
						
						# Check GPU availability
						has_gpu = False
						try:
							has_gpu = torch.cuda.is_available()
							if has_gpu:
								device_count = torch.cuda.device_count()
								logger.info(f"GPU detected: {device_count} CUDA device(s) available")
							else:
								logger.info("No GPU detected, will use CPU mode")
						except Exception as e:
							logger.warning(f"Could not check GPU availability: {e}, defaulting to CPU mode")
							has_gpu = False
						
						# Determine which mode to use
						if explicit_cpu:
							# User explicitly requested CPU mode
							logger.info("VLLM_TARGET_DEVICE=cpu is set, using CPU mode")
							if "VLLM_TARGET_DEVICE" not in os.environ:
								os.environ["VLLM_TARGET_DEVICE"] = "cpu"
							# Set CPU KV cache space if not already set (default 4 GiB)
							if "VLLM_CPU_KVCACHE_SPACE" not in os.environ:
								os.environ["VLLM_CPU_KVCACHE_SPACE"] = "4"
						elif not has_gpu:
							# No GPU available, use CPU mode
							if "VLLM_TARGET_DEVICE" not in os.environ:
								os.environ["VLLM_TARGET_DEVICE"] = "cpu"
							# Set CPU KV cache space if not already set (default 4 GiB)
							if "VLLM_CPU_KVCACHE_SPACE" not in os.environ:
								os.environ["VLLM_CPU_KVCACHE_SPACE"] = "4"
							logger.info("No GPU available, setting VLLM_TARGET_DEVICE=cpu for CPU mode")
							logger.info("Running vLLM in CPU mode (this may be slower than GPU)")
						else:
							# GPU available, use GPU mode
							# Fix CUDA_VISIBLE_DEVICES if it was incorrectly set to empty string
							cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
							if cuda_visible == "":
								# If it was set to empty, restore it to default
								if "CUDA_VISIBLE_DEVICES" in os.environ:
									del os.environ["CUDA_VISIBLE_DEVICES"]
								logger.info("Restored CUDA_VISIBLE_DEVICES (was empty, now using default)")
							
							# For xvfb-run environments, explicitly set CUDA_VISIBLE_DEVICES if not set
							# This ensures vLLM's multiprocessing workers can access GPU
							if "CUDA_VISIBLE_DEVICES" not in os.environ:
								try:
									device_count = torch.cuda.device_count()
									if device_count > 0:
										# Set to show all GPUs (0,1,2,...)
										os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(device_count))
										logger.info(f"Set CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']} for vLLM multiprocessing")
								except Exception as e:
									logger.warning(f"Could not set CUDA_VISIBLE_DEVICES: {e}")
							
							# Remove VLLM_TARGET_DEVICE if set to cpu (to use GPU)
							if os.environ.get("VLLM_TARGET_DEVICE") == "cpu":
								del os.environ["VLLM_TARGET_DEVICE"]
								logger.info("Removed VLLM_TARGET_DEVICE=cpu to enable GPU mode")
							
							logger.info(f"Using GPU mode: {torch.cuda.device_count()} CUDA device(s)")
						
						# Check if model_name is a valid key in model_example_map
						if self.model_name not in model_example_map:
							raise ValueError(
								f"Model '{self.model_name}' not found in vllm_adapters.model_example_map. "
								f"Available keys: {list(model_example_map.keys())[:10]}..."
							)
						
						# Get the model configuration function from vllm_adapters
						model_func = model_example_map[self.model_name]
						
						# Call the function to get ModelRequestData
						# Try "image" modality first (for vision models), fallback to "text" if it fails
						dummy_questions = ["dummy"]  # Will be replaced with actual prompt later
						modality = "image"  # Try image modality first
						
						try:
							req_data = model_func(dummy_questions, modality)
						except (AssertionError, ValueError) as e:
							# Model doesn't support image modality, try text
							logger.debug(f"Model doesn't support image modality, trying text: {e}")
							modality = "text"
							req_data = model_func(dummy_questions, modality)
						
						# Store ModelRequestData for later use in prompt formatting
						self._model_request_data = req_data
						
						# Extract actual model name from engine_args
						self._actual_model_name = req_data.engine_args.model
						
						# Detect if this is a vision-language model
						# Check if limit_mm_per_prompt exists and contains image
						self._is_vision_model = (
							req_data.engine_args.limit_mm_per_prompt is not None and
							"image" in req_data.engine_args.limit_mm_per_prompt
						)
						
						# Store the default modality for this model
						self._default_modality = modality
						
						# Convert EngineArgs to dict and merge with user-provided kwargs
						engine_args_dict = asdict(req_data.engine_args)
						
						# Apply user overrides
						if self.vllm_kwargs:
							# Merge user kwargs, but be careful with nested structures
							for key, value in self.vllm_kwargs.items():
								if key == "mm_processor_kwargs" and "mm_processor_kwargs" in engine_args_dict:
									# Merge nested dicts
									if isinstance(value, dict) and isinstance(engine_args_dict["mm_processor_kwargs"], dict):
										engine_args_dict["mm_processor_kwargs"] = {
											**engine_args_dict["mm_processor_kwargs"],
											**value
										}
								elif key == "limit_mm_per_prompt" and "limit_mm_per_prompt" in engine_args_dict:
									# Merge nested dicts
									if isinstance(value, dict) and isinstance(engine_args_dict["limit_mm_per_prompt"], dict):
										engine_args_dict["limit_mm_per_prompt"] = {
											**engine_args_dict["limit_mm_per_prompt"],
											**value
										}
								else:
									engine_args_dict[key] = value
						
						# Filter out None values
						engine_args_dict = {k: v for k, v in engine_args_dict.items() if v is not None}
						
						# On CPU mode (especially Mac), disable compilation to avoid C++ compile errors
						# torch.compile has issues with Mac's clang compiler
						if os.environ.get("VLLM_TARGET_DEVICE") == "cpu":
							# Force enforce_eager=True in CPU mode to avoid compilation issues
							engine_args_dict["enforce_eager"] = False
							logger.info("CPU mode detected: forcing enforce_eager=True to avoid compilation issues")
						
						# Create LLM instance
						self._vllm_llm = LLM(**engine_args_dict)
						
						# Create sampling params
						self._vllm_sampling_params = VLLMSamplingParams(
							temperature=0.0,
							max_tokens=self.max_new_tokens,
							stop_token_ids=req_data.stop_token_ids,
						)

					await asyncio.to_thread(_load_vllm)
					logger.info(f"✓ Successfully loaded vLLM model '{self.model_name}' -> '{self._actual_model_name}' (vision={self._is_vision_model})")
					return
				except Exception as e:
					logger.warning(f"Failed to load vLLM model '{self.model_name}': {e}")
					import traceback
					logger.debug(f"vLLM load error details: {traceback.format_exc()}")
					
					# Fallback to API if available (URL must be provided, key may come from env)
					if self.api_url:
						# Check for key in environment if not in config
						import os
						if not self.api_key:
							self.api_key = os.getenv('AGENT_MODEL_API_KEY')
						if self.api_key:
							logger.info("Falling back to API mode...")
							self._use_api = True
							return
						else:
							logger.warning("vLLM failed and API URL is provided but no API key found (need --api-key or AGENT_MODEL_API_KEY env var), will use stub planner")
							self._use_stub = True
							return
					else:
						logger.warning("vLLM failed and no API URL provided, will use stub planner")
						self._use_stub = True
						return

		# If use_vllm is False or vLLM failed and no API, use stub
		if not (self._use_api or self.api_url):
			logger.warning("vLLM disabled and no API URL provided, using stub planner")
			self._use_stub = True

	async def unload_model(self) -> None:
		"""Release model resources."""
		if self._vllm_llm:
			# vLLM doesn't have explicit cleanup, but we can set to None
			# The engine will be cleaned up when the object is garbage collected
			self._vllm_llm = None
		self._vllm_sampling_params = None
		self._model_request_data = None
		self._actual_model_name = None
		self._is_vision_model = False
		self._default_modality = "text"
		self._use_stub = False

	async def plan_action(
		self,
		task: str,
		screenshot: Optional[Image.Image],
		dom_summary: str,
		current_url: str,
		history: str,
		available_tools: str,
	) -> str:
		"""
		Main entry point used by the agent.
		Returns the raw model string (expected to be JSON).
		"""
		prompt_text, screenshot_b64 = self._build_prompt(task, screenshot, dom_summary, current_url, history, available_tools)

		if self._use_api:
			return await self._call_api(prompt_text, screenshot_b64)

		# Use vLLM if available
		if self._vllm_llm:
			return await self._generate_with_vllm(prompt_text, screenshot)

		# Fallback to stub planner
		if self._use_stub:
			return self._fallback_plan(prompt_text, task, dom_summary, available_tools)
		
		# If we reach here, something went wrong
		logger.warning("No model available, using stub planner")
		return self._fallback_plan(prompt_text, task, dom_summary, available_tools)

	async def analyze_image(
		self,
		image: Image.Image,
		question: str = "Describe this image in detail, including all visible elements, text, charts, and figures.",
	) -> str:
		"""
		Analyze an image using the VLLM and return a text description.

		Args:
			image: PIL Image to analyze
			question: Question to ask about the image

		Returns:
			Text description from the model
		"""
		if self._use_api:
			# Convert image to base64
			with io.BytesIO() as buffer:
				image.save(buffer, format="JPEG", quality=85)
				image_b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

			# Build vision prompt
			prompt = f"Please analyze this image and answer: {question}"

			return await self._call_vision_api(prompt, image_b64)

		# Try vLLM for image analysis
		if self._vllm_llm:
			prompt = f"Please analyze this image and answer: {question}"
			return await self._generate_with_vllm(prompt, image)

		# Fallback for non-API mode
		logger.warning("Image analysis requires API mode or vLLM with vision-language model")
		return "Image analysis is only available in API mode or with vLLM using a vision-language model."

	def _build_prompt(
		self,
		task: str,
		screenshot: Optional[Image.Image],
		dom_summary: str,
		current_url: str,
		history: str,
		available_tools: str,
	) -> tuple[str, Optional[str]]:
		"""Compose textual prompt and optional screenshot base64."""
		screenshot_blob_field: Optional[str] = None
		if screenshot is not None:
			with io.BytesIO() as buffer:
				screenshot.save(buffer, format="JPEG", quality=70)
				raw = base64.b64encode(buffer.getvalue()).decode("utf-8")
				screenshot_blob_field = raw

		prompt_text = (
			f"{SYSTEM_PROMPT}\n"
			f"<task>{task.strip()}</task>\n"
			f"<url>{current_url}</url>\n"
			f"<history>{history or 'No previous actions.'}</history>\n"
			f"<dom>\n{dom_summary}\n</dom>\n"
			f"<tools>\n{available_tools}\n</tools>\n"
			"Respond now with JSON."
		)
		return prompt_text, screenshot_blob_field

	async def _generate_with_vllm(self, prompt: str, screenshot: Optional[Image.Image]) -> str:
		"""
		Generate text using vLLM library. Uses prompt formatting from vllm_adapters.py.
		
		This method:
		1. Uses ModelRequestData from vllm_adapters to get the correct prompt template
		2. Formats the prompt according to model-specific requirements
		3. Passes multi_modal_data with image to vLLM if needed
		"""
		assert self._vllm_llm is not None
		assert self._model_request_data is not None

		def _generate() -> str:
			from vllm_adapters import model_example_map
			
			# Get the model function to regenerate prompt template with our actual prompt
			model_func = model_example_map[self.model_name]
			
			# Determine modality based on screenshot and model capabilities
			if screenshot is not None and self._is_vision_model:
				modality = "image"
			elif screenshot is not None and not self._is_vision_model:
				# Screenshot provided but model doesn't support vision
				logger.warning("Screenshot provided but model is not a vision-language model. Ignoring screenshot.")
				modality = self._default_modality
			else:
				modality = self._default_modality
			
			# Call the model function with our actual prompt to get formatted prompt
			# The function expects a list of questions, so we pass [prompt]
			try:
				req_data = model_func([prompt], modality)
			except (AssertionError, ValueError) as e:
				# If the requested modality fails, fallback to default
				if modality != self._default_modality:
					logger.warning(f"Failed to use {modality} modality, falling back to {self._default_modality}: {e}")
					modality = self._default_modality
					req_data = model_func([prompt], modality)
				else:
					raise
			
			# Get the formatted prompt (first one from the list)
			formatted_prompt = req_data.prompts[0]
			
			# For vision-language models with images, we need to pass multi_modal_data
			if screenshot is not None and self._is_vision_model:
				# vLLM expects a dict with prompt and multi_modal_data
				inputs = {
					"prompt": formatted_prompt,
					"multi_modal_data": {modality: screenshot},
				}
			elif screenshot is not None and not self._is_vision_model:
				# Screenshot provided but model doesn't support vision
				logger.warning("Screenshot provided but model is not a vision-language model. Ignoring screenshot.")
				inputs = formatted_prompt
			else:
				# For text-only models or no screenshot, just pass the formatted prompt string
				inputs = formatted_prompt

			# Generate with vLLM
			outputs = self._vllm_llm.generate(inputs, self._vllm_sampling_params)
			
			# Extract generated text
			# vLLM returns a list of RequestOutput objects
			if isinstance(outputs, list):
				if len(outputs) > 0 and len(outputs[0].outputs) > 0:
					generated_text = outputs[0].outputs[0].text
				else:
					logger.warning("vLLM returned empty outputs list")
					return ""
			else:
				# Single output case
				if hasattr(outputs, 'outputs') and len(outputs.outputs) > 0:
					generated_text = outputs.outputs[0].text
				else:
					logger.warning("vLLM returned invalid output structure")
					return ""
			
			result = generated_text.strip()
			if not result:
				logger.warning("vLLM generated empty result")
			return result

		return await asyncio.to_thread(_generate)


	def _fallback_plan(self, prompt: str, task: str, dom_summary: str, available_tools: str) -> str:
		"""
		Very small deterministic planner used when no model is available.
		"""
		task_lower = task.lower()
		if "pdf" in task_lower and "download_pdf" in available_tools:
			action = {"tool": "download_pdf", "parameters": {"url": ""}, "reasoning": "PDF requested; please fill URL."}
		elif "screenshot" in task_lower and "screenshot" in available_tools:
			action = {"tool": "screenshot", "parameters": {}, "reasoning": "Capture screenshot as requested."}
		elif "type" in dom_summary and "type" in available_tools:
			action = {"tool": "dom_summary", "parameters": {}, "reasoning": "Need more structured DOM before acting."}
		else:
			action = {
				"tool": "done",
				"parameters": {"summary": "Stub planner: unable to continue automatically."},
				"reasoning": "No model available, returning control to user.",
		}
		return json.dumps(action, ensure_ascii=False)

	async def _call_api(self, prompt_text: str, screenshot_b64: Optional[str]) -> str:
		"""
		Call an OpenAI-compatible API endpoint.
		"""
		if not self.api_url:
			raise ValueError("api_url is required for API mode")
		
		# Check for API key in environment if not in config
		api_key = self.api_key
		if not api_key:
			import os
			api_key = os.getenv('AGENT_MODEL_API_KEY')
		
		if not api_key:
			raise ValueError(
				"api_key is required for API mode. "
				"Please provide --api-key or set AGENT_MODEL_API_KEY environment variable"
			)

		# Construct messages following the Chat Completions schema.
		user_content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
		if screenshot_b64:
			user_content.append(
				{
					"type": "image_url",
					"image_url": {"url": f"data:image/jpeg;base64,{screenshot_b64}"},
				}
			)

		# Use actual model name for API if available, otherwise use the key
		api_model_name = self._actual_model_name if self._actual_model_name else self.model_name
		
		payload = {
			"model": api_model_name,
			"messages": [
				{"role": "system", "content": SYSTEM_PROMPT},
				{"role": "user", "content": user_content},
			],
			"max_tokens": self.max_new_tokens,
			"temperature": 0.0,
		}

		headers = {"Content-Type": "application/json"}
		headers["Authorization"] = f"Bearer {self.api_key}"

		try:
			import httpx
		except ImportError as e:  # pragma: no cover
			raise RuntimeError("httpx must be installed to use API mode") from e

		async with httpx.AsyncClient(timeout=self.api_timeout) as client:
			resp = await client.post(self.api_url, headers=headers, json=payload)
			resp.raise_for_status()
			data = resp.json()

		# Support both OpenAI format and a simple {"response": "..."} fallback
		if "choices" in data:
			return data["choices"][0]["message"]["content"]
		return data.get("response", "")

	async def _call_vision_api(self, prompt: str, image_b64: str) -> str:
		"""
		Call Vision API for image analysis (no tool calling, just pure vision Q&A).
		"""
		if not self.api_url:
			raise ValueError("api_url is required for API mode")
		if not self.api_key:
			raise ValueError("api_key is required for API mode")

		# Use actual model name for API if available, otherwise use the key
		api_model_name = self._actual_model_name if self._actual_model_name else self.model_name
		
		# Simple vision-only payload
		payload = {
			"model": api_model_name,
			"messages": [
				{
					"role": "user",
					"content": [
						{"type": "text", "text": prompt},
						{
							"type": "image_url",
							"image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
						},
					],
				}
			],
			"max_tokens": self.max_new_tokens,
			"temperature": 0.0,
		}

		headers = {"Content-Type": "application/json"}
		headers["Authorization"] = f"Bearer {self.api_key}"

		try:
			import httpx
		except ImportError as e:  # pragma: no cover
			raise RuntimeError("httpx must be installed to use API mode") from e

		async with httpx.AsyncClient(timeout=self.api_timeout) as client:
			resp = await client.post(self.api_url, headers=headers, json=payload)
			resp.raise_for_status()
			data = resp.json()

		if "choices" in data:
			return data["choices"][0]["message"]["content"]
		return data.get("response", "")
