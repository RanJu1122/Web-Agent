# HKU STAT7008A Final Project Topic 4: Vision-Language Web Agent

A fully autonomous web agent powered by Vision-Language Models (VLMs) that can browse the web, download research papers, extract figures, and perform visual analysis - all through natural language instructions.

## 🖼️ README Preview

<p align="center">
  <img src="images/agent-preview.png" width="720" alt="Agent preview placeholder">
</p>

## 🌟 Core Features

### 🤖 Autonomous Web Browsing
- **Visual Understanding**: Uses VLM to analyze webpage screenshots and make intelligent decisions
- **DOM Parsing**: Automatically extracts and summarizes webpage structure for precise element targeting
- **Multi-step Planning**: Executes complex workflows like search → click → download → analyze

### 📄 Academic Paper Processing
- **ArXiv Integration**: Search and download research papers from ArXiv and other sources
- **PDF Image Extraction**: Automatically extracts figures, diagrams, and charts from PDFs
- **Figure Analysis**: Uses VLM to interpret and describe extracted images in context

### 🔍 Advanced OCR & Vision
- **PaddleOCR Integration**: Extract text from images and PDFs with high accuracy
- **Vision-Language Analysis**: Leverage VLMs to understand complex diagrams, charts, and figures
- **Context-Aware Interpretation**: Analyzes images with task context for more relevant descriptions

### 🚀 Flexible Deployment
- **API Mode**: Use cloud-based qwen-vl-plus API for maximum performance
- **Local vLLM Mode**: Run Qwen2.5-VL-3B locally on 16GB+ GPUs for privacy and cost savings
- **Hybrid Approach**: Main planning via API, image analysis via local model (or vice versa)

---

## 📋 System Requirements

### For API Mode (Recommended for complex tasks)
- **Python**: 3.8+
- **RAM**: 4GB+
- **Storage**: 2GB for dependencies
- **Network**: Stable internet connection
- **API Key**: Dashscope API key for qwen-vl-plus

### For Local vLLM Mode
- **Python**: 3.8+
- **GPU**: NVIDIA GPU with 16GB+ VRAM (tested on RTX 5080 Laptop)
- **CUDA**: 11.8+ or 12.1+
- **RAM**: 16GB+ system memory
- **Storage**: 12GB+ (8GB model + dependencies)

**Tested GPU Configurations:**
- ✅ RTX 5080 Laptop (16GB) - Qwen2.5-VL-3B at `gpu_memory_utilization=0.75`
- ✅ RTX 4090 (24GB) - Qwen2.5-VL-3B/7B at default settings
- ⚠️ RTX 3060 (12GB) - May need optimization (reduce `max_model_len`, `max_num_seqs`)

---

## 🛠️ Installation

### 1. Clone the Repository
```bash
cd /home/ran/Web-Agent/work/Code/topic_4
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

**Key dependencies:**
- `vllm>=0.11.0` - Local VLM inference
- `playwright==1.48.0` - Browser automation
- `PyMuPDF>=1.24.0` - PDF processing
- `paddleocr>=2.7.0` - OCR functionality
- `torch>=2.0.0` - PyTorch with CUDA support

### 3. Install Playwright Browser
```bash
playwright install chromium
```

### 4. (Optional) Configure API Key for API Mode
```bash
# Set Dashscope API key
export AGENT_MODEL_API_KEY="your-api-key-here"

# Or add to .env file
echo "AGENT_MODEL_API_KEY=your-api-key-here" > .env
```

---

## 🚀 Quick Start

### Example Task: Analyze ArXiv Paper Figures

```bash
python main.py \
  --task "Search for 'Qwen3-VL' on ArXiv, download the latest paper, extract all figures, and describe the first figure's architecture"
```

### Mode 1: API Mode (Recommended)
Uses cloud-based qwen-vl-plus API for both planning and vision tasks.

```bash
python main.py \
  --task "Find the latest Transformer paper on ArXiv and analyze its attention mechanism diagram" \
  --api-key "your-dashscope-key"
```

**Advantages:**
- ✅ Best planning quality (qwen-vl-plus is a large, powerful model)
- ✅ No GPU required
- ✅ Handles complex multi-step tasks reliably
- ✅ Fast inference (cloud infrastructure)

**Disadvantages:**
- ❌ Requires API credits
- ❌ Network dependency
- ❌ Data sent to cloud

---

### Mode 2: Local vLLM Mode
Runs Qwen2.5-VL-3B entirely on your GPU.

```bash
python main.py \
  --task "Open Google and search for 'CUDA programming guide'" \
  --use-vllm \
  --vllm-model-name qwen2_5_vl
```

**Advantages:**
- ✅ No API costs
- ✅ Full privacy (data stays local)
- ✅ No network dependency
- ✅ Fast vision inference (~20 tokens/s on RTX 5080)

**Disadvantages:**
- ❌ Requires 16GB+ GPU
- ❌ Qwen2.5-VL-3B (3B params) has weaker planning than cloud models
- ❌ Initial model download (~8GB)

**First Run:** Downloads model from HuggingFace to `~/.cache/huggingface/hub/`
```
Downloading Qwen/Qwen2.5-VL-3B-Instruct...
Model size: ~8GB
GPU memory usage: ~11-12GB (with gpu_memory_utilization=0.75)
```

---

### Mode 3: Hybrid Mode (Advanced)
Use API for planning, local vLLM for image analysis.

```python
# In config.py or via environment variables
AGENT_MODEL_API_URL = "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
AGENT_MODEL_API_KEY = "your-key"
USE_LOCAL_VISION = True
VLLM_MODEL_NAME = "qwen2_5_vl"
```

---

## 🎯 Usage Examples

### 1. Simple Web Search
```bash
python main.py \
  --task "Search Google for 'PyTorch documentation' and open the first result"
```

### 2. Download and Analyze PDF
```bash
python main.py \
  --task "Download the Attention Is All You Need paper from ArXiv and describe Figure 1" \
  --use-vllm \
  --vllm-model-name qwen2_5_vl
```

### 3. Multi-Step Research Workflow
```bash
python main.py \
  --task "Search for the latest GPT-4 technical report, download it, extract all figures showing architecture diagrams, and summarize each one"
```

### 4. Interactive Mode
```bash
python main.py --interactive
```

Then enter tasks interactively:
```
> Search for 'Qwen2-VL paper' on Google
> Click the ArXiv link
> Download the PDF
> Extract images from the PDF
> Analyze the first image
> done
```

---

## 🏗️ Technical Architecture

### Agent Loop
```
┌─────────────────────────────────────────────────────────┐
│  1. OBSERVE: Capture screenshot + DOM summary           │
│  2. THINK: VLM analyzes state and plans next action     │
│  3. ACT: Execute action via Playwright                  │
│  4. RECORD: Log results and update history              │
│  5. CHECK: Task complete? If no, goto step 1            │
└─────────────────────────────────────────────────────────┘
```

### DOM Extraction Pipeline
```python
# playwright_snapshot.py
Browser Page → playwright.snapshot → Structured DOM JSON
                                    ↓
                          Filter irrelevant elements
                                    ↓
                          Generate text summary
                                    ↓
                          Feed to VLM for planning
```

**DOM Summary Example:**
```
<body>
  <input type="text" placeholder="Search..." />
  <button>Search</button>
  <a href="/paper.pdf">Download Paper</a>
</body>
```

### PDF Processing Pipeline
```
PDF File → PyMuPDF (fitz) → Extract images by page
                           ↓
                    Save as JPEG files
                           ↓
                    PaddleOCR (optional)
                           ↓
                    VLM analysis with context
                           ↓
                    Structured descriptions
```

### Vision-Language Analysis
```python
# tools.py: interpret_image
Task Context + Image Path → VLM Wrapper
                           ↓
                    Format prompt with task info
                           ↓
                    VLM analyzes image
                           ↓
                    Returns detailed description
```

**Example Prompt:**
```
Context: You are working on the following task: 'Analyze Qwen3-VL architecture'

Current step: Analyzing an extracted image to answer the task requirements.
Image path: pdf_images/page3_img1.jpeg (appears to be a figure from a paper)

Question: Describe this image in detail, including all visible elements, text,
charts, diagrams, and figures. If this is a figure from a paper, explain its
purpose and key findings.
```

---

## ⚙️ Configuration

### Environment Variables
```bash
# API Configuration
export AGENT_MODEL_API_URL="https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
export AGENT_MODEL_API_KEY="your-dashscope-key"

# Local vLLM Configuration
export VLLM_MODEL_NAME="qwen2_5_vl"
export CUDA_VISIBLE_DEVICES="0"  # GPU device ID

# Browser Configuration
export HEADLESS="true"  # Set to "false" to see browser window
```

### config.py Settings
```python
class AgentConfig:
    model_name: str = "qwen-vl-plus"  # API model name
    vllm_model_name: str = "qwen2_5_vl"  # Local vLLM model key
    use_vllm: bool = False  # Set True for local mode
    headless: bool = True  # Browser visibility
    max_steps: int = 40  # Max steps per task
    output_dir: str = "./outputs"  # Logs and artifacts
```

### vLLM Memory Optimization (16GB GPU)
Edit `vllm_adapters.py:1430`:

```python
engine_args = EngineArgs(
    model=model_name,
    max_model_len=4096,  # Reduce to 2048 if memory issues
    max_num_seqs=5,      # Reduce to 3 if memory issues
    gpu_memory_utilization=0.75,  # Adjust 0.6-0.85 based on available VRAM
    mm_processor_kwargs={
        "min_pixels": 28 * 28,
        "max_pixels": 1280 * 28 * 28,  # Reduce for lower memory
        "fps": 1,
    },
)
```

**Memory Usage Estimates:**
- `gpu_memory_utilization=0.75`: ~11.6 GB (safe for 16GB GPUs)
- `gpu_memory_utilization=0.85`: ~13.1 GB (tight on 16GB GPUs)
- `gpu_memory_utilization=0.90`: ~13.9 GB (may fail on 16GB GPUs)

---

## 🔧 Available Tools

The agent has access to the following tools:

| Tool | Description | Example |
|------|-------------|---------|
| `goto` | Navigate to URL | `{"tool": "goto", "parameters": {"url": "https://google.com"}}` |
| `click` | Click element | `{"tool": "click", "parameters": {"selector": {"type": "text", "value": "Search"}}}` |
| `type` | Type text | `{"tool": "type", "parameters": {"selector": {"type": "css", "value": "input"}, "text": "query"}}` |
| `press` | Press key | `{"tool": "press", "parameters": {"key": "Enter"}}` |
| `scroll` | Scroll page | `{"tool": "scroll", "parameters": {"direction": "down"}}` |
| `wait` | Wait for element | `{"tool": "wait", "parameters": {"selector": {"type": "text", "value": "Results"}}}` |
| `download_pdf` | Download PDF | `{"tool": "download_pdf", "parameters": {"url": "https://arxiv.org/pdf/2301.00001.pdf", "filename": "paper.pdf"}}` |
| `pdf_extract_images` | Extract images from PDF | `{"tool": "pdf_extract_images", "parameters": {"path": "paper.pdf"}}` |
| `interpret_image` | Analyze image with VLM | `{"tool": "interpret_image", "parameters": {"path": "pdf_images/page3_img1.jpeg"}}` |
| `screenshot` | Capture screenshot | `{"tool": "screenshot", "parameters": {}}` |
| `done` | Complete task | `{"tool": "done", "parameters": {"summary": "Task completed successfully"}}` |

---

## 📊 Performance Benchmarks

### API Mode (qwen-vl-plus)
- **Planning latency**: ~2-3s per step
- **Vision analysis**: ~3-5s per image
- **Success rate**: ~85% on complex multi-step tasks

### Local vLLM Mode (Qwen2.5-VL-3B on RTX 5080 Laptop)
- **Model loading**: ~15s (first run), ~10s (cached)
- **Planning latency**: ~4-10s per step (depends on context length)
- **Vision analysis**: ~5-8s per image
- **Inference speed**:
  - Input: 24-632 tokens/s (with KV cache)
  - Output: 2.8-19.5 tokens/s
- **GPU memory**: 7.2 GB (model) + 3.2 GB (KV cache) = ~10.4 GB total
- **Success rate**: ~60% on simple tasks, ~30% on complex multi-step workflows

**Note:** Qwen2.5-VL-3B (3B parameters) is optimized for efficiency but has weaker planning capabilities than larger models. For complex tasks, consider using API mode or upgrading to a larger GPU for Qwen2-VL-7B.

---

## 🧪 Testing

### Test vLLM Model Loading
```bash
python test_vllm.py
```

**Expected output:**
```
✓ Vision-language model loaded successfully
Image analysis result:
The image shows a neural network architecture diagram with...
```

### Test API Mode
```bash
python test_api.py
```

---

## 🧹 Cleanup and Maintenance

### Disk Space Management

Run the cleanup script to manage cache and outputs:

```bash
./cleanup.sh
```

**What it cleans:**
1. **HuggingFace model cache** (`~/.cache/huggingface/`) - ~8GB per model
2. **Project outputs** (`outputs/`) - Screenshots, PDFs, extracted images
3. **Python cache** (`__pycache__/`) - Compiled bytecode
4. **Playwright browser cache** (`~/.cache/ms-playwright/`) - ~300MB
5. **GPU memory** - Optionally kill stuck Python processes

### Manual Cleanup

```bash
# Remove model cache (forces re-download)
rm -rf ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-3B-Instruct

# Clean project outputs
rm -rf outputs/screenshots outputs/artifacts

# Clear GPU memory
nvidia-smi  # Check running processes
kill -9 <PID>  # Kill specific process
```

---

## 🐛 Troubleshooting

### GPU Out of Memory
```
ValueError: Free memory on device (X GiB) is less than desired GPU memory utilization (Y GiB)
```

**Solutions:**
1. Reduce `gpu_memory_utilization` in `vllm_adapters.py:1430` to `0.6` or `0.7`
2. Lower `max_model_len` from `4096` to `2048`
3. Decrease `max_num_seqs` from `5` to `3`
4. Close other GPU-using applications
5. Use API mode instead

### Model Download Fails (China Region)
```bash
# Use HuggingFace mirror
export HF_ENDPOINT=https://hf-mirror.com
```

### Playwright Browser Not Found
```bash
playwright install chromium
```

### PaddleOCR Plugin Error
```
ERROR: Failed to load plugin register_paddlex_genai_models
```

**This is a non-critical warning and can be safely ignored.** The OCR functionality still works correctly.

### Agent Planning Quality Issues (Local Mode)
Qwen3-VL-8B may struggle with complex tasks. Try:
1. **Simplify the task**: Break into smaller sub-tasks
2. **Use API mode**: Better planning with qwen-vl-plus
3. **Provide explicit steps**: Guide the agent with more specific instructions

---

## 📁 Project Structure

```
topic_4/
├── agent.py              # Main agent control loop
├── vllm_wrapper.py       # VLM interface (API + local vLLM)
├── vllm_adapters.py      # 70+ VLM model configurations
├── browser_controller.py # Playwright browser management
├── tools.py              # Tool registry and execution
├── dom_extractor.py      # DOM parsing and summarization
├── pdf_utils.py          # PDF image extraction
├── ocr_tools.py          # PaddleOCR integration
├── models.py             # Pydantic data models
├── config.py             # Configuration management
├── logger.py             # Structured logging
├── main.py               # CLI entry point
├── test_vllm.py          # vLLM testing script
├── test_api.py           # API testing script
├── cleanup.sh            # Cache cleanup script
├── requirements.txt      # Python dependencies
└── outputs/              # Generated files
    ├── screenshots/      # Browser screenshots
    ├── artifacts/        # Downloaded PDFs, extracted images
    └── logs/             # Agent execution logs
```

---

## 🎓 Example Workflows

### Workflow 1: ArXiv Paper Analysis
```bash
python main.py --task "Search for 'Vision Transformer ViT' on ArXiv, download the paper, extract the main architecture diagram, and explain how the patch embedding works"
```

**Agent steps:**
1. `goto("https://google.com")`
2. `type({"selector": {"type": "css", "value": "textarea[name='q']"}, "text": "Vision Transformer ViT arxiv"})`
3. `press({"key": "Enter"})`
4. `click({"selector": {"type": "text", "value": "arxiv.org"}})`
5. `download_pdf({"url": "https://arxiv.org/pdf/2010.11929.pdf", "filename": "vit.pdf"})`
6. `pdf_extract_images({"path": "vit.pdf"})`
7. `interpret_image({"path": "pdf_images/page3_img1.jpeg"})`
8. `done({"summary": "The Vision Transformer architecture uses..."})`

### Workflow 2: Documentation Navigation
```bash
python main.py --interactive
```

```
> Navigate to PyTorch documentation
> Search for 'tensor operations'
> Take a screenshot of the API reference
> done
```

---

## 🔐 Security & Privacy

### API Mode
- API requests are sent to Dashscope (Alibaba Cloud)
- Screenshots and text are transmitted over HTTPS
- Check your API provider's data retention policy

### Local vLLM Mode
- All processing happens on your machine
- No data sent to external servers
- Full control over model and data

### Best Practices
- Use environment variables for API keys (never commit to git)
- Review downloaded PDFs before processing
- Limit browser to trusted domains when possible
- Monitor GPU memory usage to prevent crashes

---

## 📚 References

### Models
- **Qwen-VL-Plus**: [Dashscope Documentation](https://help.aliyun.com/zh/dashscope/developer-reference/qwen-vl-plus-api)
- **Qwen2.5-VL**: [HuggingFace Model Card](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)
- **vLLM**: [Official Documentation](https://docs.vllm.ai/)

### Tools
- **Playwright**: [Python API Reference](https://playwright.dev/python/)
- **PaddleOCR**: [GitHub Repository](https://github.com/PaddlePaddle/PaddleOCR)
- **PyMuPDF**: [Documentation](https://pymupdf.readthedocs.io/)

---

## 🤝 Code Contributing

- **Ran Ju**: Main agent loop implementation, browser controller, vllm wrapper, propmpts biulding and image interpretation function.
- **Zhengxu Shi**: DOM extractor, playwright snapshot.
- **Xiuyin li**: Local vllm function, compatible local/api mode implemantation, function testing and improving.
- **Tianyi Fu**: Playwright Tools migration and adaptation, basic actions implementation.

---

## 🙏 Acknowledgments

- **Qwen Team** - For open-source vision-language models
- **vLLM Team** - For efficient LLM inference engine
- **Playwright Team** - For reliable browser automation
- **PaddlePaddle Team** - For PaddleOCR