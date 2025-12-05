"""
config.py - Configuration and Settings

Simple dataclass for all runtime settings.  Values can be provided via
environment variables so that the agent can be configured without editing
source code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env_bool(name: str, default: bool) -> bool:
	val = os.getenv(name)
	if val is None:
		return default
	return val.strip().lower() in ('1', 'true', 'yes', 'on')


def _env_int(name: str, default: int) -> int:
	val = os.getenv(name)
	if val is None:
		return default
	try:
		return int(val)
	except ValueError:
		return default


def _env_str(name: str, default: str | None = None) -> str | None:
	val = os.getenv(name)
	return val if val is not None else default


@dataclass
class AgentConfig:
	"""Central configuration structure for the Topic4 agent."""

	# Model / API settings
	model_name: str = field(default_factory=lambda: _env_str('AGENT_MODEL_NAME', 'qwen-vl-plus'))
	device: str = field(default_factory=lambda: _env_str('AGENT_DEVICE', 'cpu'))
	max_new_tokens: int = field(default_factory=lambda: _env_int('AGENT_MAX_NEW_TOKENS', 512))
	model_api_url: str | None = field(default_factory=lambda: _env_str('AGENT_MODEL_API_URL'))
	model_api_key: str | None = field(default_factory=lambda: _env_str('AGENT_MODEL_API_KEY'))
	api_timeout: int = field(default_factory=lambda: _env_int('AGENT_MODEL_API_TIMEOUT', 60))
	use_vllm: bool = field(default_factory=lambda: _env_bool('AGENT_USE_VLLM', True))
	vllm_model_name: str = field(default_factory=lambda: _env_str('AGENT_VLLM_MODEL_NAME', 'qwen3_vl'))
	
	# Browser settings
	headless: bool = field(default_factory=lambda: _env_bool('AGENT_BROWSER_HEADLESS', False))
	viewport_width: int = field(default_factory=lambda: _env_int('AGENT_VIEWPORT_WIDTH', 1280))
	viewport_height: int = field(default_factory=lambda: _env_int('AGENT_VIEWPORT_HEIGHT', 720))
	browser_timeout: int = field(default_factory=lambda: _env_int('AGENT_BROWSER_TIMEOUT', 30000))

	# Agent loop settings
	max_steps: int = field(default_factory=lambda: _env_int('AGENT_MAX_STEPS', 40))
	task_timeout: int = field(default_factory=lambda: _env_int('AGENT_TASK_TIMEOUT', 600))
	max_consecutive_failures: int = field(default_factory=lambda: _env_int('AGENT_MAX_CONSECUTIVE_FAILURES', 3))
	post_action_wait_ms: int = field(default_factory=lambda: _env_int('AGENT_POST_ACTION_WAIT_MS', 500))
	history_context_length: int = field(default_factory=lambda: _env_int('AGENT_HISTORY_CONTEXT', 10))
