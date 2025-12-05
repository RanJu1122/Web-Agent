"""
logger.py - Structured Logging System

Lightweight wrapper around Python's logging module.  It provides
convenience helpers for the agent (info/warning/error/debug) and a method
to persist the final history as JSON for later inspection.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterable

from models import AgentStep


class AgentLogger:
	def __init__(
		self,
		log_dir: Path,
		session_id: str,
		level: int = logging.INFO,
	) -> None:
		self.log_dir = Path(log_dir)
		self.log_dir.mkdir(parents=True, exist_ok=True)
		self.session_id = session_id

		self._logger = logging.getLogger(f"web_agent.{session_id}")
		self._logger.setLevel(level)
		self._logger.propagate = False

		# clear previous handlers (when running multiple sessions in same process)
		self._logger.handlers.clear()

		file_handler = logging.FileHandler(self.log_dir / f"{session_id}.log", encoding="utf-8")
		file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))

		console_handler = logging.StreamHandler()
		console_handler.setFormatter(logging.Formatter("%(message)s"))

		self._logger.addHandler(file_handler)
		self._logger.addHandler(console_handler)

	def info(self, msg: str, **kwargs) -> None:
		self._logger.info(msg, extra=kwargs if kwargs else None)

	def warning(self, msg: str, **kwargs) -> None:
		self._logger.warning(msg, extra=kwargs if kwargs else None)

	def error(self, msg: str, **kwargs) -> None:
		self._logger.error(msg, extra=kwargs if kwargs else None)

	def debug(self, msg: str, **kwargs) -> None:
		self._logger.debug(msg, extra=kwargs if kwargs else None)

	def save_session_summary(self, history: Iterable[AgentStep]) -> None:
		"""Dump action history to JSON for debugging."""
		try:
			path = self.log_dir / f"{self.session_id}_history.json"
			# Exclude screenshot from serialization (PIL Image is not JSON serializable)
			data = [step.model_dump(exclude={'browser_state': {'screenshot'}}) for step in history]
			with path.open("w", encoding="utf-8") as fp:
				json.dump(data, fp, ensure_ascii=False, indent=2)
		except Exception as exc:
			self._logger.error(f"Failed to save session summary: {exc}")
