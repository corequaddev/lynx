from typing import Optional
import logging
import traceback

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

# Load YOLO model
yolo_model = get_yolo_model(model_path='weights/icon_detect/model.pt')

# Load BOTH caption models for comparison
print("Loading Florence2 model...")
florence_model_processor = get_caption_model_processor(model_name="florence2", model_name_or_path="weights/icon_caption_florence")
print("Florence2 loaded!")

print("Loading Moondream2 model...")
moondream_model_processor = get_caption_model_processor(model_name="moondream2", model_name_or_path="vikhyatk/moondream2")
print("Moondream2 loaded!")

# Brutalist CSS Theme
BRUTALIST_CSS = """
/* Brutalist Design System */
:root {
    --bg-dark: #0a0a0a;
    --bg-card: #141414;
    --accent-lynx: #ff6b35;
    --accent-google: #4285f4;
    --text-primary: #ffffff;
    --text-secondary: #888888;
    --border-brutal: 3px solid #333;
}

.gradio-container {
    background: var(--bg-dark) !important;
    font-family: 'JetBrains Mono', 'Fira Code', monospace !important;
}

.main-header {
    text-align: center;
    padding: 2rem 0;
    border-bottom: 4px solid #333;
    margin-bottom: 2rem;
}

.main-header h1 {
    font-size: 3rem;
    font-weight: 900;
    letter-spacing: -2px;
    text-transform: uppercase;
    margin: 0;
    background: linear-gradient(135deg, #ff6b35, #4285f4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.model-card {
    background: var(--bg-card);
    border: var(--border-brutal);
    padding: 1.5rem;
}

.lynx-header {
    display: flex;
    align-items: center;
    gap: 1rem;
    padding: 1rem;
    background: linear-gradient(135deg, #ff6b35 0%, #ff8c42 100%);
    border: 4px solid #000;
    margin-bottom: 1rem;
}

.google-header {
    display: flex;
    align-items: center;
    gap: 1rem;
    padding: 1rem;
    background: linear-gradient(135deg, #4285f4 0%, #34a853 50%, #fbbc05 75%, #ea4335 100%);
    border: 4px solid #000;
    margin-bottom: 1rem;
}

.model-title {
    font-size: 1.8rem;
    font-weight: 900;
    color: #000;
    text-transform: uppercase;
    letter-spacing: 2px;
    margin: 0;
}

.timing-badge {
    background: #1a1a1a;
    border: 2px solid #333;
    padding: 0.5rem 1rem;
    font-family: monospace;
    font-size: 0.9rem;
}

.comparison-banner {
    background: linear-gradient(90deg, #ff6b35, #4285f4);
    padding: 1rem;
    text-align: center;
    font-weight: bold;
    font-size: 1.2rem;
    color: #000;
    border: 4px solid #000;
    margin: 1rem 0;
}

button.primary {
    background: linear-gradient(135deg, #ff6b35, #ff8c42) !important;
    border: 4px solid #000 !important;
    font-weight: 900 !important;
    text-transform: uppercase !important;
    letter-spacing: 2px !important;
    transition: transform 0.1s !important;
}

button.primary:hover {
    transform: translate(-2px, -2px) !important;
    box-shadow: 4px 4px 0 #000 !important;
}

.input-panel {
    background: #1a1a1a;
    border: 4px solid #333;
    padding: 1.5rem;
}
"""

MARKDOWN = """
<div class="main-header">
    <h1>⚡ PARSER ARENA ⚡</h1>
    <p style="color: #666; font-size: 1.1rem; margin-top: 0.5rem;">LYNX vs ML Kit — Who Parses Better?</p>
</div>
"""

LYNX_HEADER = """
<div class="lynx-header">
    <span style="font-size: 3rem;">🐆</span>
    <div>
        <h2 class="model-title">LYNX</h2>
        <span style="font-size: 0.8rem; color: #000;">Fast & Furious</span>
    </div>
</div>
"""

GOOGLE_HEADER = """
<div class="google-header">
    <img src="https://www.google.com/images/branding/googlelogo/2x/googlelogo_color_92x30dp.png" style="height: 40px; filter: brightness(0);">
    <div>
        <h2 class="model-title">ML Kit</h2>
        <span style="font-size: 0.8rem; color: #000;">Powered by Google</span>
    </div>
</div>
"""

DEVICE = torch.device('cuda')


def process_single_model(image_input, box_threshold, iou_threshold, use_paddleocr, imgsz, caption_model_processor, model_name):
    """Process image with a single caption model and return results with timing"""
    try:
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
        dino_labled_img, label_coordinates, parsed_content_list = get_som_labeled_img(
            image_input, yolo_model, BOX_TRESHOLD=box_threshold, 
            output_coord_in_ratio=True, ocr_bbox=ocr_bbox,
            draw_bbox_config=draw_bbox_config, 
            caption_model_processor=caption_model_processor, 
            ocr_text=text, iou_threshold=iou_threshold, imgsz=imgsz
        )
        caption_time = timer.time() - caption_start
        
        # Decode image
        image = Image.open(io.BytesIO(base64.b64decode(dino_labled_img)))
        
        total_time = timer.time() - start_time
        
        # Format parsed content
        parsed_lines = []
        for i, item in enumerate(parsed_content_list):
            content = item.get('content', 'N/A') if isinstance(item, dict) else str(item)
            parsed_lines.append(f"{i}: {content}")
        parsed_content = '\n'.join(parsed_lines)
        
        timing_info = f"```\n⏱️ OCR: {ocr_time:.2f}s\n🎯 Caption: {caption_time:.2f}s\n📊 TOTAL: {total_time:.2f}s\n```"
        
        return image, parsed_content, timing_info, total_time
        
    except Exception as e:
        logger.error(f"{model_name} error: {traceback.format_exc()}")
        return None, f"Error: {str(e)}", "```\n⚠️ FAILED\n```", 0


def process_comparison(image_input, box_threshold, iou_threshold, use_paddleocr, imgsz):
    """Process image with both models and return comparison results"""
    if image_input is None:
        raise gr.Error("Please upload an image first")
    
    logger.info("="*50)
    logger.info("Starting COMPARISON processing")
    
    # Process with LYNX (Florence2)
    logger.info("Processing with LYNX...")
    florence_img, florence_content, florence_timing, florence_total = process_single_model(
        image_input, box_threshold, iou_threshold, use_paddleocr, imgsz,
        florence_model_processor, "LYNX"
    )
    
    # Process with ML Kit (Moondream2)
    logger.info("Processing with ML Kit...")
    moondream_img, moondream_content, moondream_timing, moondream_total = process_single_model(
        image_input, box_threshold, iou_threshold, use_paddleocr, imgsz,
        moondream_model_processor, "ML Kit"
    )
    
    # Create comparison summary
    if florence_total > 0 and moondream_total > 0:
        speedup = moondream_total / florence_total
        if speedup > 1:
            summary = f"""<div class="comparison-banner">🏆 LYNX WINS! {speedup:.1f}x FASTER than ML Kit</div>"""
        else:
            summary = f"""<div class="comparison-banner">🏆 ML Kit WINS! {1/speedup:.1f}x FASTER than LYNX</div>"""
    else:
        summary = """<div class="comparison-banner">⚠️ COMPARISON UNAVAILABLE</div>"""
    
    logger.info(f"Comparison complete: LYNX={florence_total:.2f}s, ML Kit={moondream_total:.2f}s")
    
    return (
        florence_img, florence_content, florence_timing,
        moondream_img, moondream_content, moondream_timing,
        summary
    )


# Build Gradio UI with Brutalist Theme
with gr.Blocks(title="Parser Arena", css=BRUTALIST_CSS, theme=gr.themes.Base(
    primary_hue="orange",
    secondary_hue="blue",
    neutral_hue="stone",
    font=gr.themes.GoogleFont("JetBrains Mono")
)) as demo:
    
    gr.HTML(MARKDOWN)
    
    with gr.Row():
        with gr.Column(scale=1, elem_classes="input-panel"):
            gr.Markdown("### 📸 INPUT")
            image_input_component = gr.Image(type='pil', label='Drop Screenshot Here', height=300)
            
            with gr.Row():
                box_threshold_component = gr.Slider(
                    label='Box Threshold', minimum=0.01, maximum=1.0, step=0.01, value=0.05)
                iou_threshold_component = gr.Slider(
                    label='IOU Threshold', minimum=0.01, maximum=1.0, step=0.01, value=0.1)
            
            with gr.Row():
                use_paddleocr_component = gr.Checkbox(label='Use PaddleOCR', value=True)
                imgsz_component = gr.Slider(
                    label='Detection Size', minimum=640, maximum=1920, step=32, value=640)
            
            submit_button_component = gr.Button(
                value='⚔️ BATTLE!', variant='primary', size='lg')
    
    # Winner banner
    comparison_summary = gr.HTML("<div class='comparison-banner' style='opacity:0.5'>UPLOAD IMAGE TO START</div>")
    
    with gr.Row(equal_height=True):
        # LYNX Column
        with gr.Column(elem_classes="model-card"):
            gr.HTML(LYNX_HEADER)
            florence_timing = gr.Markdown("*Awaiting battle...*")
            florence_image = gr.Image(type='pil', label='LYNX Output', height=400)
            florence_content = gr.Textbox(label='Parsed Elements', lines=12, max_lines=15)
        
        # ML Kit Column  
        with gr.Column(elem_classes="model-card"):
            gr.HTML(GOOGLE_HEADER)
            moondream_timing = gr.Markdown("*Awaiting battle...*")
            moondream_image = gr.Image(type='pil', label='ML Kit Output', height=400)
            moondream_content = gr.Textbox(label='Parsed Elements', lines=12, max_lines=15)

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
            comparison_summary
        ]
    )

demo.launch(share=True, server_port=7861, server_name='127.0.0.1')
