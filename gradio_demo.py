from typing import Optional
import logging
import traceback
import subprocess

import gradio as gr
import numpy as np
import torch
from PIL import Image
import io
import time as timer

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('omniparser_debug.log')
    ]
)
logger = logging.getLogger(__name__)


import base64, os
from util.utils import check_ocr_box, get_yolo_model, get_caption_model_processor, get_som_labeled_img
import torch
from PIL import Image


def get_gpu_stats():
    """Get GPU memory usage and utilization"""
    if not torch.cuda.is_available():
        return {"available": False}
    
    try:
        # Get memory info from PyTorch
        gpu_memory_allocated = torch.cuda.memory_allocated() / (1024**3)  # GB
        gpu_memory_reserved = torch.cuda.memory_reserved() / (1024**3)  # GB
        gpu_memory_total = torch.cuda.get_device_properties(0).total_memory / (1024**3)  # GB
        gpu_name = torch.cuda.get_device_name(0)
        
        # Try to get utilization via nvidia-smi
        try:
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'],
                capture_output=True, text=True, timeout=2
            )
            gpu_util = int(result.stdout.strip()) if result.returncode == 0 else 0
        except:
            gpu_util = 0
        
        return {
            "available": True,
            "name": gpu_name,
            "memory_used": gpu_memory_allocated,
            "memory_reserved": gpu_memory_reserved,
            "memory_total": gpu_memory_total,
            "utilization": gpu_util
        }
    except Exception as e:
        return {"available": False, "error": str(e)}


def format_gpu_stats():
    """Format GPU stats for display"""
    stats = get_gpu_stats()
    if not stats["available"]:
        return "GPU: Not Available"
    
    mem_pct = (stats["memory_used"] / stats["memory_total"]) * 100
    return f"""**{stats['name']}**
| Metric | Value |
|--------|-------|
| Memory Used | {stats['memory_used']:.2f} GB / {stats['memory_total']:.2f} GB ({mem_pct:.1f}%) |
| Memory Reserved | {stats['memory_reserved']:.2f} GB |
| GPU Utilization | {stats['utilization']}% |"""


# Load YOLO model
yolo_model = get_yolo_model(model_path='weights/icon_detect/model.pt')

# Load BOTH caption models for comparison
print("Loading Florence2 model...")
florence_model_processor = get_caption_model_processor(model_name="florence2", model_name_or_path="weights/icon_caption_florence")
print("Florence2 loaded!")

print("Loading Moondream2 model...")
moondream_model_processor = get_caption_model_processor(model_name="moondream2", model_name_or_path="vikhyatk/moondream2")
print("Moondream2 loaded!")

# Research Paper Style CSS
RESEARCH_CSS = """
/* Research Paper UI Design */
:root {
    --bg-primary: #0d1117;
    --bg-secondary: #161b22;
    --bg-tertiary: #21262d;
    --border-color: #30363d;
    --text-primary: #e6edf3;
    --text-secondary: #8b949e;
    --accent-blue: #58a6ff;
    --accent-green: #3fb950;
    --accent-orange: #d29922;
    --accent-red: #f85149;
}

.gradio-container {
    background: var(--bg-primary) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    max-width: 1400px !important;
}

.research-header {
    text-align: center;
    padding: 2rem 1rem;
    border-bottom: 1px solid var(--border-color);
    margin-bottom: 1.5rem;
}

.research-header h1 {
    font-size: 1.8rem;
    font-weight: 600;
    color: var(--text-primary);
    margin: 0 0 0.5rem 0;
}

.research-header .subtitle {
    color: var(--text-secondary);
    font-size: 0.95rem;
}

.research-header .authors {
    color: var(--accent-blue);
    font-size: 0.85rem;
    margin-top: 0.5rem;
}

.stats-panel {
    background: var(--bg-secondary);
    border: 1px solid var(--border-color);
    border-radius: 6px;
    padding: 1rem;
    margin-bottom: 1rem;
}

.model-section {
    background: var(--bg-secondary);
    border: 1px solid var(--border-color);
    border-radius: 6px;
    padding: 1rem;
    min-width: 0;
}

.model-header {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.75rem 1rem;
    background: var(--bg-tertiary);
    border-radius: 6px;
    margin-bottom: 1rem;
    border-left: 4px solid var(--accent-blue);
}

.model-header.lynx {
    border-left-color: #ff9500;
    background: linear-gradient(90deg, rgba(255, 149, 0, 0.1), transparent);
}

.model-header.mlkit {
    border-left-color: #4285f4;
    background: linear-gradient(90deg, rgba(66, 133, 244, 0.1), transparent);
}

.model-header h3 {
    margin: 0;
    font-size: 1.1rem;
    font-weight: 600;
    color: var(--text-primary);
}

.model-header .badge {
    font-size: 0.75rem;
    padding: 0.2rem 0.5rem;
    border-radius: 12px;
    background: var(--bg-primary);
    color: var(--text-secondary);
}

.metrics-table {
    background: var(--bg-tertiary);
    border-radius: 4px;
    padding: 0.75rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.85rem;
}

.result-banner {
    background: var(--bg-tertiary);
    border: 1px solid var(--border-color);
    border-radius: 6px;
    padding: 1rem;
    text-align: center;
    margin: 1rem 0;
}

.result-banner.winner {
    border-color: var(--accent-green);
    background: rgba(63, 185, 80, 0.1);
}

.result-banner h3 {
    margin: 0;
    color: var(--accent-green);
    font-weight: 600;
}

.gpu-panel {
    background: linear-gradient(135deg, rgba(88, 166, 255, 0.1), rgba(63, 185, 80, 0.1));
    border: 1px solid var(--border-color);
    border-radius: 6px;
    padding: 0.75rem 1rem;
}

button.primary {
    background: var(--accent-blue) !important;
    border: none !important;
    font-weight: 500 !important;
    border-radius: 6px !important;
}

button.primary:hover {
    background: #79b8ff !important;
}

.config-panel {
    background: var(--bg-secondary);
    border: 1px solid var(--border-color);
    border-radius: 6px;
    padding: 1rem;
}
"""

HEADER_HTML = """
<div class="research-header">
    <h1>Screen Element Detection Benchmark</h1>
    <p class="subtitle">Comparative Analysis of Vision-Language Models for GUI Parsing</p>
    <p class="authors">LYNX vs ML Kit</p>
</div>
"""

LYNX_HEADER = """
<div class="model-header lynx">
    <div style="width: 40px; height: 40px; background: linear-gradient(135deg, #ff9500, #ff6b00); border-radius: 8px; display: flex; align-items: center; justify-content: center;">
        <span style="font-size: 1.4rem; font-weight: bold; color: #000;">L</span>
    </div>
    <div style="flex: 1;">
        <h3 style="margin: 0; font-size: 1.1rem; font-weight: 600; color: #e6edf3;">LYNX</h3>
    </div>
</div>
"""

MLKIT_HEADER = """
<div class="model-header mlkit">
    <div style="width: 40px; height: 40px; background: linear-gradient(135deg, #4285f4, #34a853); border-radius: 8px; display: flex; align-items: center; justify-content: center;">
        <span style="font-size: 1.2rem; font-weight: bold; color: #fff;">G</span>
    </div>
    <div style="flex: 1;">
        <h3 style="margin: 0; font-size: 1.1rem; font-weight: 600; color: #e6edf3;">ML Kit</h3>
    </div>
</div>
"""

DEVICE = torch.device('cuda')


def process_single_model(image_input, box_threshold, iou_threshold, use_paddleocr, imgsz, caption_model_processor, model_name):
    """Process image with a single caption model and return results with timing and GPU stats"""
    try:
        # Get initial GPU stats
        gpu_start = get_gpu_stats()
        start_time = timer.time()
        
        box_overlay_ratio = image_input.size[0] / 3200
        draw_bbox_config = {
            'text_scale': 0.8 * box_overlay_ratio,
            'text_thickness': max(int(2 * box_overlay_ratio), 1),
            'text_padding': max(int(3 * box_overlay_ratio), 1),
            'thickness': max(int(3 * box_overlay_ratio), 1),
        }

        # OCR
        ocr_start = timer.time()
        ocr_bbox_rslt, is_goal_filtered = check_ocr_box(
            image_input, display_img=False, output_bb_format='xyxy', 
            goal_filtering=None, easyocr_args={'paragraph': False, 'text_threshold':0.9}, 
            use_paddleocr=use_paddleocr
        )
        text, ocr_bbox = ocr_bbox_rslt
        ocr_time = timer.time() - ocr_start
        
        # YOLO + Captioning
        caption_start = timer.time()
        torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        
        dino_labled_img, label_coordinates, parsed_content_list = get_som_labeled_img(
            image_input, yolo_model, BOX_TRESHOLD=box_threshold, 
            output_coord_in_ratio=True, ocr_bbox=ocr_bbox,
            draw_bbox_config=draw_bbox_config, 
            caption_model_processor=caption_model_processor, 
            ocr_text=text, iou_threshold=iou_threshold, imgsz=imgsz
        )
        caption_time = timer.time() - caption_start
        
        # Get peak GPU memory
        peak_memory = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0
        
        # Decode image
        image = Image.open(io.BytesIO(base64.b64decode(dino_labled_img)))
        
        total_time = timer.time() - start_time
        
        # Get final GPU stats
        gpu_end = get_gpu_stats()
        
        # Format parsed content
        parsed_lines = []
        for i, item in enumerate(parsed_content_list):
            content = item.get('content', 'N/A') if isinstance(item, dict) else str(item)
            parsed_lines.append(f"{i}: {content}")
        parsed_content = '\n'.join(parsed_lines)
        
        # Format timing with GPU stats
        num_elements = len(parsed_content_list)
        timing_info = f"""| Metric | Value |
|--------|-------|
| OCR Time | {ocr_time:.2f}s |
| Captioning Time | {caption_time:.2f}s |
| **Total Time** | **{total_time:.2f}s** |
| Elements Detected | {num_elements} |
| Peak GPU Memory | {peak_memory:.2f} GB |
| Throughput | {num_elements/caption_time:.1f} elem/s |"""
        
        return image, parsed_content, timing_info, total_time, num_elements
        
    except Exception as e:
        logger.error(f"{model_name} error: {traceback.format_exc()}")
        return None, f"Error: {str(e)}", "| Error | Failed |", 0, 0


def process_comparison(image_input, box_threshold, iou_threshold, use_paddleocr, imgsz):
    """Process image with both models and return comparison results"""
    if image_input is None:
        raise gr.Error("Please upload an image first")
    
    logger.info("="*50)
    logger.info("Starting BENCHMARK")
    
    # Get initial GPU state
    initial_gpu = format_gpu_stats()
    
    # Process with LYNX (Florence2)
    logger.info("Benchmarking LYNX (Florence-2)...")
    florence_img, florence_content, florence_timing, florence_total, florence_elements = process_single_model(
        image_input, box_threshold, iou_threshold, use_paddleocr, imgsz,
        florence_model_processor, "LYNX"
    )
    
    # Process with ML Kit (Moondream2)
    logger.info("Benchmarking ML Kit (Moondream-2)...")
    moondream_img, moondream_content, moondream_timing, moondream_total, moondream_elements = process_single_model(
        image_input, box_threshold, iou_threshold, use_paddleocr, imgsz,
        moondream_model_processor, "ML Kit"
    )
    
    # Get final GPU state
    final_gpu = format_gpu_stats()
    
    # Create comparison summary
    if florence_total > 0 and moondream_total > 0:
        speedup = moondream_total / florence_total
        if speedup > 1:
            summary = f"""### Benchmark Results

| Model | Time | Elements | Throughput |
|-------|------|----------|------------|
| **LYNX** | {florence_total:.2f}s | {florence_elements} | {florence_elements/florence_total:.1f}/s |
| ML Kit | {moondream_total:.2f}s | {moondream_elements} | {moondream_elements/moondream_total:.1f}/s |

**Winner: LYNX** — {speedup:.1f}x faster inference"""
        else:
            summary = f"""### Benchmark Results

| Model | Time | Elements | Throughput |
|-------|------|----------|------------|
| LYNX | {florence_total:.2f}s | {florence_elements} | {florence_elements/florence_total:.1f}/s |
| **ML Kit** | {moondream_total:.2f}s | {moondream_elements} | {moondream_elements/moondream_total:.1f}/s |

**Winner: ML Kit** — {1/speedup:.1f}x faster inference"""
    else:
        summary = "### Benchmark Failed\nOne or both models encountered an error."
    
    logger.info(f"Benchmark complete: LYNX={florence_total:.2f}s, ML Kit={moondream_total:.2f}s")
    
    return (
        florence_img, florence_content, florence_timing,
        moondream_img, moondream_content, moondream_timing,
        summary, final_gpu
    )


def refresh_gpu():
    """Refresh GPU stats display"""
    return format_gpu_stats()


# Build Gradio UI with Research Theme
with gr.Blocks(title="Screen Element Detection Benchmark", css=RESEARCH_CSS, theme=gr.themes.Base(
    primary_hue="blue",
    secondary_hue="green", 
    neutral_hue="gray",
    font=gr.themes.GoogleFont("Inter")
)) as demo:
    
    gr.HTML(HEADER_HTML)
    
    # GPU Stats Panel
    with gr.Row():
        with gr.Column():
            gr.Markdown("### System Information")
            gpu_stats_display = gr.Markdown(format_gpu_stats())
            refresh_gpu_btn = gr.Button("🔄 Refresh GPU Stats", size="sm")
            refresh_gpu_btn.click(fn=refresh_gpu, outputs=gpu_stats_display)
    
    with gr.Row():
        # Configuration Panel
        with gr.Column(scale=1, elem_classes="config-panel"):
            gr.Markdown("### Input Configuration")
            image_input_component = gr.Image(type='pil', label='Test Image', height=280)
            
            gr.Markdown("#### Detection Parameters")
            with gr.Row():
                box_threshold_component = gr.Slider(
                    label='Confidence Threshold', minimum=0.01, maximum=1.0, step=0.01, value=0.05)
                iou_threshold_component = gr.Slider(
                    label='NMS IoU Threshold', minimum=0.01, maximum=1.0, step=0.01, value=0.1)
            
            with gr.Row():
                use_paddleocr_component = gr.Checkbox(label='PaddleOCR', value=True)
                imgsz_component = gr.Slider(
                    label='Input Resolution', minimum=640, maximum=1920, step=32, value=640)
            
            submit_button_component = gr.Button(
                value='▶ Run Benchmark', variant='primary', size='lg')
    
    # Results Summary
    gr.Markdown("---")
    comparison_summary = gr.Markdown("*Upload an image and run the benchmark to see comparative results.*")
    
    # Live GPU during processing
    gpu_live = gr.Markdown("", visible=True)
    
    with gr.Row(equal_height=True):
        # LYNX Column
        with gr.Column(elem_classes="model-section"):
            gr.HTML(LYNX_HEADER)
            florence_timing = gr.Markdown("*Waiting for benchmark...*")
            florence_image = gr.Image(type='pil', label='Detection Output', height=380)
            florence_content = gr.Textbox(label='Detected Elements', lines=10, max_lines=12)
        
        # ML Kit Column  
        with gr.Column(elem_classes="model-section"):
            gr.HTML(MLKIT_HEADER)
            moondream_timing = gr.Markdown("*Waiting for benchmark...*")
            moondream_image = gr.Image(type='pil', label='Detection Output', height=380)
            moondream_content = gr.Textbox(label='Detected Elements', lines=10, max_lines=12)

    submit_button_component.click(
        fn=process_comparison,
        inputs=[
            image_input_component,
            box_threshold_component,
            iou_threshold_component,
            use_paddleocr_component,
            imgsz_component
        ],
        outputs=[
            florence_image, florence_content, florence_timing,
            moondream_image, moondream_content, moondream_timing,
            comparison_summary, gpu_live
        ]
    )
    
    # Footer
    gr.Markdown("""
---
<p style="text-align: center; color: #8b949e; font-size: 0.85rem;">
    Based on <a href="https://github.com/microsoft/OmniParser" style="color: #58a6ff;">Microsoft OmniParser</a> • 
    Models: Florence-2 (Microsoft), Moondream-2 (vikhyatk)
</p>
""")

demo.launch(share=True, server_port=7861, server_name='127.0.0.1')
