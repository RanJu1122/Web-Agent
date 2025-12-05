"""
main.py - Application Entry Point

This file wires together the configuration, agent runtime and a small CLI.
It supports two modes:
1. One-shot task execution via --task
2. Interactive multi-turn session via --interactive

Configuration defaults come from AgentConfig / environment variables, but the
CLI offers a few convenient overrides (model name, API URL/key, headless mode,
output directory).
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from agent import interactive_session, run_agent
from config import AgentConfig


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Topic4 Web Agent CLI")
	parser.add_argument(
		"--task",
		type=str,
		help="Natural language task to execute (required unless --interactive)",
	)
	parser.add_argument(
		"--interactive",
		action="store_true",
		help="Run in interactive multi-turn mode",
	)
	parser.add_argument(
		"--output",
		type=str,
		default="./outputs",
		help="Directory for logs, screenshots, and artifacts",
	)
	parser.add_argument("--model", type=str, help="Override model name")
	parser.add_argument("--api-url", type=str, help="Override model API URL")
	parser.add_argument("--api-key", type=str, help="Override model API key")
	parser.add_argument(
		"--headless",
		action="store_true",
		help="Force browser headless mode on",
	)
	parser.add_argument(
		"--headed",
		action="store_true",
		help="Force browser headless mode off",
	)
	parser.add_argument(
		"--use-vllm",
		action="store_true",
		help="Use vLLM for model inference",
	)
	parser.add_argument(
		"--vllm-model-name",
		type=str,
		help="vLLM model name to use for model inference",
	)

	return parser.parse_args()


def build_config(args: argparse.Namespace) -> AgentConfig:
	cfg = AgentConfig()
	if args.model:
		cfg.model_name = args.model
	if args.api_url:
		cfg.model_api_url = args.api_url
	if args.api_key:
		cfg.model_api_key = args.api_key
	if args.headless:
		cfg.headless = True
	if args.headed:
		cfg.headless = False
	if args.use_vllm:
		cfg.use_vllm = True
	if args.vllm_model_name:
		cfg.vllm_model_name = args.vllm_model_name
	return cfg


async def main_async() -> None:
	args = parse_args()
	cfg = build_config(args)

	if args.interactive:
		await interactive_session(config=cfg, output_dir=args.output)
		return

	if not args.task:
		print("Error: --task is required unless --interactive is set.", file=sys.stderr)
		sys.exit(1)

	result = await run_agent(task=args.task, config=cfg, output_dir=args.output)
	print(f"Status: {result['status']}")
	print(f"Steps taken: {result['steps_taken']}")
	print(f"Total duration: {result['total_duration']:.2f}s")
	if result.get("final_result"):
		print(f"Final result: {result['final_result']}")


def main() -> None:
	asyncio.run(main_async())


if __name__ == "__main__":
	main()
