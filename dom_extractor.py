"""
dom_extractor.py - DOM summary wrapper

This module now reuses playwright_snapshot.snapshot_existing_page so the agent
and dom_summary tool share the same rich Markdown output (with [i_xxx] indexes
and control listings).
"""

from __future__ import annotations

from playwright.async_api import Page

from playwright_snapshot import snapshot_existing_page


class DOMExtractor:
	def __init__(self, full_page: bool = False, wait_after_load: int = 500) -> None:
		self.full_page = full_page
		self.wait_after_load = wait_after_load

	async def extract(self, page: Page) -> str:
		result = await snapshot_existing_page(
			page=page,
			full_page=self.full_page,
			wait_after_load=self.wait_after_load,
		)
		return result.get("markdown", "DOM summary unavailable.")
