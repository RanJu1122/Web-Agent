"""
models.py - Data Models and Types

Concrete Pydantic models the agent uses at runtime. These mirror the
browser-use style contracts so the VLLM engine, tool executor, and logging
modules can share the same structured data.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, Optional

from PIL import Image
from pydantic import BaseModel, Field, ConfigDict


class TaskStatus(str, Enum):
	PENDING = "pending"
	RUNNING = "running"
	COMPLETED = "completed"
	TIMEOUT = "timeout"
	FAILED = "failed"
	INTERRUPTED = "interrupted"
	MAX_STEPS_REACHED = "max_steps_reached"


class ToolCall(BaseModel):
	"""One tool call planned by the LLM."""

	tool_name: str = Field(..., description="The name of the tool to execute")
	parameters: Dict[str, Any] = Field(default_factory=dict, description="Tool parameters as a flat object")
	reasoning: str = Field(default="", description="LLM rationale (optional)")


class ToolResult(BaseModel):
	"""Result of a single tool execution."""

	success: bool
	tool_name: str
	error: Optional[str] = None
	data: Dict[str, Any] = Field(default_factory=dict)


class BrowserState(BaseModel):
	"""Current browser-observed state."""

	model_config = ConfigDict(arbitrary_types_allowed=True)

	screenshot: Optional[Image.Image] = None  # PIL Image (optional)
	dom_summary: str
	url: str
	title: str
	timestamp: str


class AgentStep(BaseModel):
	"""Record a single agent step of observe-act-feedback."""

	step_number: int
	timestamp: str
	browser_state: BrowserState
	tool_call: ToolCall
	tool_result: ToolResult
	duration_seconds: float
