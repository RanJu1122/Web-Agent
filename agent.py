"""
agent.py - Main Web Agent Controller

Core orchestration module that implements the multi-round agent loop:
1. Captures browser state (screenshot + DOM summary)
2. Sends state to local VLLM for action planning
3. Executes the planned action via Playwright
4. Records results and checks for task completion
5. Maintains conversation history for stateful sessions

Entry point for running the web agent with natural language instructions.
Supports follow-up queries within the same browser session.
"""

import asyncio
import json
import time
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image

from browser_controller import BrowserController
from models import AgentStep, BrowserState, TaskStatus, ToolCall, ToolResult
from tools import ToolExecutor
from vllm_wrapper import VLLMWrapper
from logger import AgentLogger
from config import AgentConfig
from playwright_snapshot import snapshot_existing_page


class WebAgent:
	"""
	Autonomous web agent that executes natural language tasks.

	The agent operates in a loop:
	1. Observe: Capture screenshot and DOM state
	2. Think: Ask VLLM to decide next action
	3. Act: Execute the chosen action
	4. Record: Log results and update history
	5. Repeat until task complete or limit reached
	"""

	def __init__(
		self,
		config: AgentConfig | None = None,
		output_dir: str | Path = "./outputs",
	) -> None:
		"""
		Initialize the web agent.

		Args:
			config: Agent configuration (uses defaults if None)
			output_dir: Directory for logs, screenshots, and artifacts
		"""
		self.config = config or AgentConfig()
		self.output_dir = Path(output_dir)

		# Create output directories
		self.output_dir.mkdir(parents=True, exist_ok=True)
		(self.output_dir / "logs").mkdir(exist_ok=True)
		(self.output_dir / "screenshots").mkdir(exist_ok=True)
		(self.output_dir / "artifacts").mkdir(exist_ok=True)

		# Core components (initialized in start())
		self._browser: BrowserController | None = None
		self._vllm: VLLMWrapper | None = None
		self._tool_executor: ToolExecutor | None = None
		self._logger: AgentLogger | None = None

		# Session state
		self._history: list[AgentStep] = []
		self._current_task: str = ""
		self._task_status: TaskStatus = TaskStatus.PENDING
		self._step_count: int = 0
		self._session_id: str = ""
		self._started: bool = False

	async def __aenter__(self) -> "WebAgent":
		"""Async context manager entry."""
		await self.start()
		return self

	async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
		"""Async context manager exit."""
		await self.stop()

	async def start(self) -> None:
		"""
		Initialize all agent components.

		Starts browser, loads VLLM, and prepares for task execution.
		"""
		assert not self._started, "Agent already started"

		self._session_id = datetime.now().strftime("%Y%m%d_%H%M%S")

		# Initialize logger
		self._logger = AgentLogger(
			log_dir=self.output_dir / "logs",
			session_id=self._session_id,
		)
		self._logger.info("Starting web agent", session_id=self._session_id)

		# Initialize browser
		self._logger.info("Launching browser...")
		self._browser = BrowserController(
			headless=self.config.headless,
			viewport_width=self.config.viewport_width,
			viewport_height=self.config.viewport_height,
			default_timeout=self.config.browser_timeout,
		)
		await self._browser.start()
		self._logger.info("Browser launched successfully")

		# Initialize VLLM
		# Determine whether to use API or local vLLM
		# Priority: API mode (if both model_api_url and model_api_key are provided) > vLLM mode (if use_vllm is True and vllm_model_name is not None)
		
		# Fix CUDA environment before loading vLLM (critical when ocr_tools.py has been imported)
		# ocr_tools.py may have set CUDA_VISIBLE_DEVICES="" at module import time
		import os
		if self.config.use_vllm and bool(self.config.vllm_model_name):
			cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
			if cuda_visible == "":
				# If CUDA_VISIBLE_DEVICES was set to empty (e.g., by ocr_tools.py),
				# restore it to default (remove the env var) so vLLM can access GPU
				if "CUDA_VISIBLE_DEVICES" in os.environ:
					del os.environ["CUDA_VISIBLE_DEVICES"]
				self._logger.info("Restored CUDA_VISIBLE_DEVICES for vLLM (was empty)")
		
		# Check if API mode is available (both URL and key must be provided)
		use_api = bool(self.config.model_api_url and self.config.model_api_key)
		
		# Check if vLLM mode is available (use_vllm must be True and vllm_model_name must not be None)
		use_vllm = self.config.use_vllm and bool(self.config.vllm_model_name)
		
		if use_api:
			# API mode: use model_name for API
			model_name = self.config.model_name
			api_url = self.config.model_api_url
			api_key = self.config.model_api_key
			self._logger.info(f"Using API mode with model: {model_name}")
			self._logger.info(f"API URL: {api_url}")
		elif use_vllm:
			# Local vLLM mode: use vllm_model_name
			model_name = self.config.vllm_model_name
			api_url = None
			api_key = None
			self._logger.info(f"Using local vLLM with model: {model_name}")
		else:
			# Neither API nor vLLM available, will use stub planner
			model_name = self.config.model_name
			api_url = None
			api_key = None
			self._logger.warning("Neither API nor vLLM is available, will use stub planner")
		
		self._vllm = VLLMWrapper(
			model_name=model_name,
			device=self.config.device,
			max_new_tokens=self.config.max_new_tokens,
			api_url=api_url,
			api_key=api_key,
			api_timeout=self.config.api_timeout,
			use_vllm=use_vllm and not use_api,  # Only use vLLM if not using API
		)
		await self._vllm.load_model()
		if use_api:
			self._logger.info("API model loaded successfully")
		elif use_vllm:
			self._logger.info("Local vLLM model loaded successfully")
		else:
			self._logger.info("Stub planner initialized")

		# Initialize tool executor
		self._tool_executor = ToolExecutor(
			browser=self._browser,
			artifacts_dir=self.output_dir / "artifacts",
			vllm_wrapper=self._vllm,
		)

		self._started = True
		self._logger.info("Web agent initialized and ready")

	async def stop(self) -> None:
		"""
		Cleanup and shutdown all components.

		Closes browser, unloads model, and saves final logs.
		"""
		if self._logger:
			self._logger.info("Stopping web agent...")

		if self._browser is not None:
			await self._browser.close()
			self._browser = None

		if self._vllm is not None:
			await self._vllm.unload_model()
			self._vllm = None

		self._tool_executor = None

		if self._logger:
			self._logger.info("Web agent stopped")
			self._logger.save_session_summary(self._history)

		self._started = False

	async def run(
		self,
		task: str,
		max_steps: int | None = None,
		reset_history: bool = True,
	) -> dict[str, Any]:
		"""
		Execute a task with the web agent.

		Args:
			task: Natural language task description
			max_steps: Maximum number of steps (None uses config default)
			reset_history: Whether to clear history before running

		Returns:
			dict with keys: success, steps_taken, final_result, history
		"""
		assert self._started, "Agent not started. Call start() first."
		assert self._browser is not None
		assert self._vllm is not None
		assert self._tool_executor is not None
		assert self._logger is not None

		if max_steps is None:
			max_steps = self.config.max_steps

		if reset_history:
			self._history = []
			self._step_count = 0

		self._current_task = task
		self._task_status = TaskStatus.RUNNING
		self._logger.info(f"Starting task: {task}")

		# Update tool executor with current task for context-aware operations
		if self._tool_executor:
			self._tool_executor.current_task = task

		start_time = time.time()
		final_result: dict[str, Any] = {}
		consecutive_failures = 0

		try:
			# Main agent loop
			for step in range(max_steps):
				self._step_count = step + 1
				step_start_time = time.time()

				self._logger.info(f"=== Step {self._step_count}/{max_steps} ===")

				# Check for timeout
				elapsed = time.time() - start_time
				if elapsed > self.config.task_timeout:
					self._logger.warning(f"Task timeout after {elapsed:.1f}s")
					self._task_status = TaskStatus.TIMEOUT
					break

				# 1. OBSERVE - Capture current browser state
				self._logger.info("Observing browser state...")
				browser_state = await self._observe()

				# Save screenshot for this step
				screenshot_path = self.output_dir / "screenshots" / f"step_{self._step_count:03d}.jpg"
				if browser_state.screenshot is not None:
					browser_state.screenshot.save(screenshot_path)
					self._logger.debug(f"Screenshot saved: {screenshot_path}")

				# 2. THINK - Ask VLLM for next action
				self._logger.info("Planning next action...")
				tool_call = await self._think(browser_state)

				if tool_call is None:
					self._logger.error("VLLM failed to produce valid action")
					consecutive_failures += 1
					if consecutive_failures >= self.config.max_consecutive_failures:
						self._task_status = TaskStatus.FAILED
						break
					continue

				self._logger.info(f"Planned action: {tool_call.tool_name}({tool_call.parameters})")

				# 3. ACT - Execute the chosen action
				self._logger.info("Executing action...")
				tool_result = await self._act(tool_call)

				self._logger.info(f"Action result: success={tool_result.success}")
				if not tool_result.success:
					self._logger.warning(f"Action failed: {tool_result.error}")
					consecutive_failures += 1
				else:
					consecutive_failures = 0

				# 4. RECORD - Log this step
				step_duration = time.time() - step_start_time
				agent_step = AgentStep(
					step_number=self._step_count,
					timestamp=datetime.now().isoformat(),
					browser_state=browser_state,
					tool_call=tool_call,
					tool_result=tool_result,
					duration_seconds=step_duration,
				)
				self._history.append(agent_step)

				self._logger.info(f"Step completed in {step_duration:.2f}s")

				# 5. CHECK TERMINATION
				if tool_call.tool_name == "done":
					self._logger.info("Task marked as complete by agent")
					self._task_status = TaskStatus.COMPLETED
					final_result = tool_result.data
					break

				if consecutive_failures >= self.config.max_consecutive_failures:
					self._logger.error(f"Too many consecutive failures ({consecutive_failures})")
					self._task_status = TaskStatus.FAILED
					break

				# Small delay between steps to avoid overwhelming the system
				await asyncio.sleep(0.5)

			else:
				# Loop completed without break (max steps reached)
				self._logger.warning(f"Max steps reached ({max_steps})")
				self._task_status = TaskStatus.MAX_STEPS_REACHED

		except KeyboardInterrupt:
			self._logger.warning("Task interrupted by user")
			self._task_status = TaskStatus.INTERRUPTED
		except Exception as e:
			self._logger.error(f"Task failed with exception: {str(e)}")
			self._task_status = TaskStatus.FAILED
			raise

		total_duration = time.time() - start_time
		self._logger.info(
			f"Task finished: status={self._task_status.value}, "
			f"steps={self._step_count}, duration={total_duration:.2f}s"
		)

		return {
			"success": self._task_status == TaskStatus.COMPLETED,
			"status": self._task_status.value,
			"steps_taken": self._step_count,
			"total_duration": total_duration,
			"final_result": final_result,
			"history": self._history,
		}

	async def followup(self, instruction: str) -> dict[str, Any]:
		"""
		Execute a follow-up instruction in the same session.

		Preserves browser state and history from previous tasks.

		Args:
			instruction: Follow-up natural language instruction

		Returns:
			Same as run()
		"""
		self._logger.info(f"Follow-up instruction: {instruction}")
		return await self.run(
			task=instruction,
			reset_history=False,  # Keep previous history
		)

	async def _observe(self) -> BrowserState:
		"""
		Capture the current browser state.

		Returns:
			BrowserState containing screenshot, DOM summary, URL, and title
		"""
		assert self._browser is not None

		# Use snapshot pipeline to capture DOM + screenshot bytes
		snapshot = await snapshot_existing_page(
			self._browser.page,
			full_page=False,
			wait_after_load=200,
		)
		dom_summary = snapshot.get("markdown", "DOM summary unavailable.")
		screenshot = None
		screenshot_bytes = snapshot.get("screenshot_bytes")
		if screenshot_bytes:
			try:
				screenshot = Image.open(BytesIO(screenshot_bytes))
			except Exception as e:
				self._logger.warning(f"Failed to decode snapshot screenshot: {e}")

		return BrowserState(
			screenshot=screenshot,
			dom_summary=dom_summary,
			url=snapshot["meta"].get("url", ""),
			title=snapshot["meta"].get("title", ""),
			timestamp=datetime.now().isoformat(),
		)

	async def _think(self, browser_state: BrowserState) -> ToolCall | None:
		"""
		Ask VLLM to decide the next action.

		Args:
			browser_state: Current browser state

		Returns:
			ToolCall describing the next action, or None if parsing failed
		"""
		assert self._vllm is not None
		assert self._tool_executor is not None

		# Build context for VLLM
		tool_descriptions = self._tool_executor.get_tool_descriptions()

		# Convert history to text format for context
		history_text = self._format_history_for_vllm()

		try:
			response = await self._vllm.plan_action(
				task=self._current_task,
				screenshot=browser_state.screenshot,
				dom_summary=browser_state.dom_summary,
				current_url=browser_state.url,
				history=history_text,
				available_tools=tool_descriptions,
			)

			# Parse VLLM response into ToolCall
			tool_call = self._parse_vllm_response(response)
			return tool_call

		except Exception as e:
			self._logger.error(f"VLLM inference failed: {str(e)}")
			return None

	async def _act(self, tool_call: ToolCall) -> ToolResult:
		"""
		Execute a tool call.

		Args:
			tool_call: The tool to execute with parameters

		Returns:
			ToolResult with success status and data
		"""
		assert self._tool_executor is not None

		try:
			result = await self._tool_executor.execute(tool_call)

			# Post-action synchronization to stabilize subsequent observation
			# Applies to common actions that change page state
			if result.success:
				try:
					action = (tool_call.tool_name or "").lower()
					# Determine if we should wait after this action
					should_wait = action in {"goto", "click", "type", "press"}
					if should_wait:
						# Tool-level overrides
						params = tool_call.parameters or {}
						wait_selector = params.get("wait_selector")
						wait_mode = (params.get("wait") or "").lower()  # "networkidle" | "selector" | "sleep"
						post_wait_ms = params.get(
							"post_wait_ms",
							getattr(self.config, "post_action_wait_ms", 500),
						)

						# Prefer explicit selector wait if provided
						if isinstance(wait_selector, str) and wait_selector.strip():
							self._logger.debug(f"Post-action wait_for_selector: {wait_selector}")
							await self._browser.wait_for_selector(wait_selector, state="visible")
						elif wait_mode == "networkidle" or action == "goto":
							# Network idle is often a good default after navigation
							self._logger.debug("Post-action wait_for_load_state: networkidle")
							# Accessing underlying Playwright page directly is acceptable here
							await self._browser.page.wait_for_load_state("networkidle")
						else:
							# Fallback to a short sleep to allow UI to settle
							try:
								ms = int(post_wait_ms) if post_wait_ms is not None else 0
								if ms > 0:
									self._logger.debug(f"Post-action sleep: {ms}ms")
									await asyncio.sleep(ms / 1000)
							except Exception:
								pass
				except Exception as e:
					self._logger.warning(f"Post-action wait failed: {str(e)}")

			return result
		except Exception as e:
			self._logger.error(f"Tool execution failed: {str(e)}")
			return ToolResult(
				success=False,
				tool_name=tool_call.tool_name,
				error=str(e),
				data={},
			)

	def _format_history_for_vllm(self) -> str:
		"""
		Format action history as text for VLLM context.

		Returns:
			Formatted string of recent actions and results
		"""
		if not self._history:
			return "No previous actions."

		# Only include recent history to fit context window
		recent_history = self._history[-self.config.history_context_length :]

		lines = []
		for step in recent_history:
			action_str = f"{step.tool_call.tool_name}({json.dumps(step.tool_call.parameters)})"

			if step.tool_result.success:
				# Include result data for tools that return important information
				if step.tool_result.data:
					# Format data compactly for context
					data_preview = json.dumps(step.tool_result.data, ensure_ascii=False)
					# Truncate very long data to avoid context bloat
					if len(data_preview) > 500:
						data_preview = data_preview[:500] + "..."
					result_str = f"success, returned: {data_preview}"
				else:
					result_str = "success"
			else:
				result_str = f"failed: {step.tool_result.error}"

			lines.append(f"Step {step.step_number}: {action_str} -> {result_str}")

		return "\n".join(lines)

	def _parse_vllm_response(self, response: str) -> ToolCall | None:
		"""
		Parse VLLM text response into a ToolCall.

		Expected format:
		```json
		{
			"tool": "tool_name",
			"parameters": {"param1": "value1", ...},
			"reasoning": "why this action"
		}
		```

		Args:
			response: Raw text response from VLLM

		Returns:
			ToolCall object or None if parsing failed
		"""
		try:
			# Prefer strict JSON-only responses
			s = (response or "").strip()
			json_str = None
			if s.startswith("{") and s.endswith("}"):
				json_str = s
			elif "```json" in s:
				start = s.index("```json") + 7
				end = s.index("```", start)
				json_str = s[start:end].strip()
			elif "```" in s:
				start = s.index("```") + 3
				end = s.index("```", start)
				json_str = s[start:end].strip()
			else:
				# Fallback: try largest braced block
				if "{" in s and "}" in s:
					start = s.index("{")
					end = s.rindex("}") + 1
					json_str = s[start:end]

			if not json_str:
				self._logger.error("No JSON content found in VLLM response")
				self._logger.debug(f"Raw response: {response}")
				return None

			parsed = json.loads(json_str)
			if not isinstance(parsed, dict):
				self._logger.error("Parsed JSON is not an object")
				return None

			tool_name = parsed.get("tool", parsed.get("action", "")).strip() if isinstance(parsed.get("tool", parsed.get("action", "")), str) else ""
			parameters = parsed.get("parameters", parsed.get("params", {}))
			if not isinstance(parameters, dict):
				parameters = {}
			reasoning = parsed.get("reasoning", parsed.get("thought", ""))

			if not tool_name:
				self._logger.warning("No tool name found in parsed JSON")
				self._logger.debug(f"Response content: {response}")
				return None

			# Warn if non-JSON content was present (violates JSON-only contract)
			if not s.startswith("{"):
				self._logger.warning("VLLM returned extra text around JSON; prefer JSON-only responses")

			return ToolCall(
				tool_name=tool_name,
				parameters=parameters,
				reasoning=reasoning if isinstance(reasoning, str) else "",
			)

		except (json.JSONDecodeError, ValueError) as e:
			self._logger.error(f"Failed to parse VLLM response: {e}")
			self._logger.debug(f"Raw response: {response}")
			return None

	def get_history(self) -> list[AgentStep]:
		"""Get the current action history."""
		return self._history.copy()

	def get_status(self) -> TaskStatus:
		"""Get the current task status."""
		return self._task_status

	def get_step_count(self) -> int:
		"""Get the number of steps taken."""
		return self._step_count


async def run_agent(
	task: str,
	config: AgentConfig | None = None,
	output_dir: str = "./outputs",
) -> dict[str, Any]:
	"""
	Convenience function to run a single task.

	Args:
		task: Natural language task description
		config: Agent configuration
		output_dir: Output directory for artifacts

	Returns:
		Task execution results
	"""
	async with WebAgent(config=config, output_dir=output_dir) as agent:
		return await agent.run(task)


async def interactive_session(
	config: AgentConfig | None = None,
	output_dir: str = "./outputs",
) -> None:
	"""
	Run an interactive session with the web agent.

	Allows multiple tasks and follow-up instructions.

	Args:
		config: Agent configuration
		output_dir: Output directory for artifacts
	"""
	async with WebAgent(config=config, output_dir=output_dir) as agent:
		print("Web Agent Interactive Session")
		print("Type 'quit' or 'exit' to end session")
		print("Type 'reset' to clear history")
		print("-" * 40)

		first_task = True
		while True:
			try:
				prompt = "Task: " if first_task else "Follow-up: "
				user_input = input(prompt).strip()

				if not user_input:
					continue

				if user_input.lower() in ("quit", "exit"):
					print("Ending session...")
					break

				if user_input.lower() == "reset":
					agent._history = []
					agent._step_count = 0
					first_task = True
					print("History cleared.")
					continue

				if first_task:
					result = await agent.run(user_input)
					first_task = False
				else:
					result = await agent.followup(user_input)

				print(f"\nResult: {result['status']}")
				print(f"Steps taken: {result['steps_taken']}")
				print(f"Duration: {result['total_duration']:.2f}s")

				if result["final_result"]:
					print(f"Output: {result['final_result']}")
				print("-" * 40)

			except KeyboardInterrupt:
				print("\nInterrupted. Type 'quit' to exit.")
			except Exception as e:
				print(f"Error: {str(e)}")
