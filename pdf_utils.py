"""
pdf_utils.py - PDF Processing Utilities

Small helpers built on PyMuPDF (fitz) for:
- extract_text(path): return plain text of the PDF
- extract_images(path, output_dir): save embedded images and return their metadata
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import fitz  # PyMuPDF


def extract_text(pdf_path: str) -> str:
	"""
	Read the full PDF and return concatenated text.
	"""
	path = Path(pdf_path)
	if not path.exists():
		raise FileNotFoundError(f"PDF not found: {pdf_path}")

	with fitz.open(path) as doc:
		chunks: List[str] = []
		for page in doc:
			chunks.append(page.get_text("text"))
		return "\n".join(chunks).strip()


def extract_images(pdf_path: str, output_dir: str | Path) -> list[dict]:
	"""
	Extract embedded images and save them to output_dir.

	Returns a list of dicts: {path, page, width, height, ext}
	"""
	path = Path(pdf_path)
	if not path.exists():
		raise FileNotFoundError(f"PDF not found: {pdf_path}")

	output_dir = Path(output_dir)
	output_dir.mkdir(parents=True, exist_ok=True)

	results: list[dict] = []
	with fitz.open(path) as doc:
		for page_index in range(len(doc)):
			page = doc[page_index]
			for img_index, img in enumerate(page.get_images(full=True)):
				xref = img[0]
				base_image = doc.extract_image(xref)
				img_bytes = base_image["image"]
				ext = base_image.get("ext", "png")

				out_path = output_dir / f"page{page_index+1}_img{img_index+1}.{ext}"
				out_path.write_bytes(img_bytes)

				results.append(
					{
						"path": str(out_path),
						"page": page_index + 1,
						"width": base_image.get("width"),
						"height": base_image.get("height"),
						"ext": ext,
					}
				)
	return results

def extract_specific_images(pdf_path: str, output_dir: str | Path, target_text: str = "Figure 1") -> list[dict]:
	"""
	Extract images from pages containing the target caption text.

	Returns a list of dicts: {path, page, width, height, ext}
	
	Strategy:
		1. Find pages containing the target caption text (e.g., "Figure 1")
		2. Extract all images from these pages
		3. Save all candidate images for manual verification
	"""
	path = Path(pdf_path)
	if not path.exists():
		raise FileNotFoundError(f"PDF not found: {pdf_path}")

	output_dir = Path(output_dir)
	output_dir.mkdir(parents=True, exist_ok=True)

	results: list[dict] = []
	with fitz.open(path) as doc:
		caption_pages = []
		
		# First pass: find all relevant pages
		for page_num in range(len(doc)):
			page = doc[page_num]
			text = page.get_text("text")
			
			if target_text.lower() in text.lower():
				# Check if it's a caption block (starts with 'fig' or 'figure')
				for block in page.get_text("blocks"):
					if len(block) >= 5 and target_text.lower() in block[4].lower():
						if block[4].strip().lower().startswith(('fig', 'figure')):
							caption_pages.append(page_num)
							break

		if not caption_pages:
			return []

		# Second pass: extract all images from identified pages
		for page_index in caption_pages:
			page = doc[page_index]
			for img_index, img in enumerate(page.get_images(full=True)):
				xref = img[0]
				base_image = doc.extract_image(xref)
				img_bytes = base_image["image"]
				ext = base_image.get("ext", "png")

				out_path = output_dir / f"page{page_index+1}_img{img_index+1}.{ext}"
				out_path.write_bytes(img_bytes)

				results.append(
					{
						"path": str(out_path),
						"page": page_index + 1,
						"width": base_image.get("width"),
						"height": base_image.get("height"),
						"ext": ext,
					}
				)
	return results
