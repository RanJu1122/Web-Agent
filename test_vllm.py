#!/usr/bin/env python3
"""
Example: How to use vLLM to call local models

This example demonstrates three usage modes:
1. Using vLLM library (recommended, faster on GPU)
2. Using Transformers library (CPU or fallback option)
3. Using API mode (remote service)
"""

import asyncio
from vllm_wrapper import VLLMWrapper
from PIL import Image

async def example_vision_language():
	"""Example usage of local vision-language model inference with vLLM"""
	
	wrapper = VLLMWrapper(
		model_name="qwen3_vl",
		use_vllm=True,
		max_new_tokens=1024,
		vllm_kwargs={
			# Optional: override default settings from vllm_adapters
			"max_model_len": 8192,
			"gpu_memory_utilization": 0.85,
		}
	)
	
	try:
		await wrapper.load_model()
		
		# Check if vision model is loaded successfully
		if hasattr(wrapper, '_is_vision_model') and wrapper._is_vision_model:
			print("✓ Vision-language model loaded successfully")
		elif hasattr(wrapper, '_vllm_llm') and wrapper._vllm_llm:
			print("✓ Vision-language model loaded successfully (using vLLM)")
		else:
			print("⚠️  Warning: Vision-language model may not be loaded correctly")
		
		image = Image.open("outputs/artifacts/pdf_images/page3_img1.jpeg")
		
		# Analyze image
		description = await wrapper.analyze_image(
			image,
			question="Interpret this figure by describing its purpose and key findings."
		)
		
		print(f"Image analysis result:\n{description}")
	except ImportError as e:
		print(f"❌ Load failed: Missing dependencies")
		print(f"   Error: {e}")
		print(f"   Please install: pip install torchvision qwen-vl-utils")
		raise
	finally:
		await wrapper.unload_model()

if __name__ == "__main__":
	asyncio.run(example_vision_language())
