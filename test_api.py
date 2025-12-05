import base64
import os
from pathlib import Path

from openai import OpenAI


def main() -> None:
	client = OpenAI(
		api_key=os.getenv("DASHSCOPE_API_KEY"),
		base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
	)

	image_path = Path("screenshots/step_001.jpeg")
	image_bytes = image_path.read_bytes()
	image_b64 = base64.b64encode(image_bytes).decode("utf-8")
	data_url = f"data:image/jpeg;base64,{image_b64}"

	completion = client.chat.completions.create(
		model="qwen-vl-plus",
		messages=[
			{
				"role": "user",
				"content": [
					{
						"type": "image_url",
						"image_url": {"url": data_url},
					},
					{"type": "text", "text": "请描述这张图片。"},
				],
			}
		],
	)
	print(completion.model_dump_json())


if __name__ == "__main__":
	main()
