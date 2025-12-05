"""
ocr_tools.py - OCR extraction using PaddleOCR (CPU mode)
Designed for integration with Local VLLM Web Agent.
Compatible with both Standard PaddleOCR and PaddleX (v3/v5) formats.
"""
import os
import logging
import fitz  # PyMuPDF
import cv2
import numpy as np

# 压制日志
logging.getLogger("ppocr").setLevel(logging.ERROR)

# 全局变量缓存 OCR 引擎
_OCR_ENGINE = None
# 保存原始的 CUDA_VISIBLE_DEVICES，以便恢复
_ORIGINAL_CUDA_VISIBLE_DEVICES = None

def get_ocr_engine():
    """懒加载 OCR 引擎 (Singleton Pattern)"""
    global _OCR_ENGINE, _ORIGINAL_CUDA_VISIBLE_DEVICES
    
    # 只在首次调用时设置 CUDA 环境（延迟设置，避免影响 vLLM）
    if _ORIGINAL_CUDA_VISIBLE_DEVICES is None:
        _ORIGINAL_CUDA_VISIBLE_DEVICES = os.environ.get("CUDA_VISIBLE_DEVICES")
        # 强制禁用 GPU（仅对 PaddleOCR）
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["FLAGS_use_gpu"] = "0"
    
    if _OCR_ENGINE is None:
        try:
            from paddleocr import PaddleOCR
            # 使用最简配置，避免版本参数冲突
            # 禁用 use_angle_cls 防止报错
            _OCR_ENGINE = PaddleOCR(use_angle_cls=False, lang='en', show_log=False)
        except ImportError:
            raise RuntimeError("PaddleOCR not installed.")
        except Exception as e:
            # 如果 show_log 不支持，尝试更简配置
            print(f"Warning: Standard init failed ({e}), trying minimal init...")
            from paddleocr import PaddleOCR
            _OCR_ENGINE = PaddleOCR(use_angle_cls=False, lang='en')
                
    return _OCR_ENGINE

def pdf_to_img_array(page):
    """PDF页转 numpy 图片数组"""
    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
    img_data = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
    if pix.n == 4:
        img_data = cv2.cvtColor(img_data, cv2.COLOR_RGBA2BGR)
    elif pix.n == 3:
        img_data = cv2.cvtColor(img_data, cv2.COLOR_RGB2BGR)
    return img_data

def parse_ocr_result(data):
    """
    智能解析 PaddleOCR 返回结果 (兼容 List 和 Dict 格式)
    """
    lines = []
    if not data: 
        return ""

    # 情况 1: PaddleOCR 标准格式 (List of Lists)
    if isinstance(data, list):
        for item in data:
            # 处理标准 OCR 结果
            if isinstance(item, list):
                for inner_item in item:
                    # 标准结构: [[[x,y],..], ("text", score)]
                    if isinstance(inner_item, list) and len(inner_item) == 2:
                         if isinstance(inner_item[1], (list, tuple)):
                             lines.append(inner_item[1][0])
            
            # 情况 2: PaddleX / Structure 格式 (List of Dicts)
            elif isinstance(item, dict):
                # 这种格式通常包含 'rec_texts', 'text', 'res' 等键
                if 'rec_texts' in item:
                    # 某些版本返回 rec_texts 列表
                    if isinstance(item['rec_texts'], list):
                        lines.extend(item['rec_texts'])
                elif 'text' in item:
                    lines.append(item['text'])
                elif 'res' in item and isinstance(item['res'], list):
                     for res_item in item['res']:
                         if 'text' in res_item:
                             lines.append(res_item['text'])

    # 情况 3: 直接是 Dict (PaddleX 某些单图模式)
    elif isinstance(data, dict):
        if 'rec_texts' in data:
             lines.extend(data['rec_texts'])
        elif 'res' in data:
             for res_item in data['res']:
                 if 'text' in res_item:
                     lines.append(res_item['text'])

    return "\n".join(lines)

def ocr_pdf(pdf_path: str, max_pages: int = None) -> dict:
    """
    识别 PDF 内容。
    """
    if not os.path.exists(pdf_path):
        return {"success": False, "error": f"File not found: {pdf_path}"}

    try:
        ocr = get_ocr_engine()
        doc = fitz.open(pdf_path)
        total_pages = len(doc)
        
        pages_to_run = total_pages
        if max_pages and max_pages > 0:
            pages_to_run = min(max_pages, total_pages)

        full_text = []
        
        for i in range(pages_to_run):
            try:
                page = doc[i]
                img = pdf_to_img_array(page)
                
                # 调用 OCR (不传 cls 参数)
                result = ocr.ocr(img)
                
                # 解析结果
                page_text = parse_ocr_result(result)
                
                if page_text.strip():
                    full_text.append(f"--- Page {i+1} ---\n{page_text}")
                else:
                    # 调试信息：如果还是空，打印原始数据结构看看
                    # print(f"Debug Page {i+1} raw result type: {type(result)}")
                    full_text.append(f"--- Page {i+1} ---\n(No text detected)")
            except Exception as e:
                error_msg = str(e)
                print(f"Error on page {i+1}: {error_msg}")
                full_text.append(f"--- Page {i+1} ---\n(Error processing page: {error_msg})")

        doc.close()
        
        # 自动保存 txt
        try:
            txt_path = os.path.splitext(pdf_path)[0] + "_ocr.txt"
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write("\n\n".join(full_text))
        except Exception:
            pass
        
        return {
            "success": True,
            "text": "\n\n".join(full_text),
            "pages_processed": pages_to_run
        }

    except Exception as e:
        return {"success": False, "error": str(e)}

def ocr_image(image_path: str) -> dict:
    """
    识别单张图片内容。
    """
    if not os.path.exists(image_path):
        return {"success": False, "error": f"File not found: {image_path}"}

    try:
        ocr = get_ocr_engine()
        img = cv2.imread(image_path)
        if img is None:
            return {"success": False, "error": "Failed to load image via OpenCV"}

        result = ocr.ocr(img)
        text = parse_ocr_result(result)
        
        return {
            "success": True,
            "text": text
        }
    except Exception as e:
        return {"success": False, "error": str(e)}