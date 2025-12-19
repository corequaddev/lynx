# 🐆 LYNX - Parser Arena

A brutalist-themed UI screen parsing tool that compares two vision-language models for GUI element detection and captioning.

## 🎯 Overview

Parser Arena runs the same screenshot through two different captioning models and compares their performance:

| Model | Internal Name | Speed | Description |
|-------|--------------|-------|-------------|
| **LYNX** | Florence2 | ⚡ Fast | Microsoft's Florence-2 model, optimized for batch processing |
| **ML Kit** | Moondream2 | 🐢 Slow | vikhyatk's Moondream2 VLM, processes icons one-by-one |

## 🚀 Quick Start

```bash
# Navigate to the project
cd c:\mmid\OmniParser

# Run the demo
python gradio_demo.py
```

**Local URL:** http://127.0.0.1:7861

## 📁 Project Structure

```
OmniParser/
├── gradio_demo.py          # Main UI - Parser Arena with brutalist theme
├── util/
│   └── utils.py            # Model loading & captioning functions
├── weights/
│   ├── icon_detect/        # YOLO model for icon detection
│   └── icon_caption_florence/  # Florence2 weights
└── .gitignore
```

## ⚙️ Configuration

### Model Revisions
- **Moondream2**: Pinned to `2024-08-26` revision (stable on Windows)
- **Attention**: Uses `eager` implementation (Flash Attention 2 not available on Windows)

### Key Files Modified

#### `gradio_demo.py`
- Brutalist CSS theme with dark mode
- Side-by-side model comparison layout
- LYNX header (🐆 orange gradient)
- ML Kit header (Google rainbow gradient)
- Winner banner with speedup calculation

#### `util/utils.py`
- Fixed Moondream2 loading with pinned revision
- `get_parsed_content_icon_moondream()` uses correct API:
  ```python
  image_embeds = model.encode_image(img)
  caption = model.answer_question(image_embeds, prompt, tokenizer)
  ```

## 🎨 UI Features

- **Dark brutalist theme** with JetBrains Mono font
- **⚔️ BATTLE!** button to start comparison
- **Timing breakdown** for each model (OCR + Captioning)
- **🏆 Winner banner** showing which model is faster

## 📊 Typical Performance

| Stage | LYNX | ML Kit |
|-------|------|--------|
| OCR | ~2-3s | ~2-3s |
| Captioning (68 icons) | ~3-5s | ~90-120s |
| **Total** | **~5-8s** | **~95-125s** |

LYNX is typically **15-20x faster** than ML Kit.

## 🔧 Requirements

- Python 3.10+
- CUDA GPU (tested on RTX 3050 4GB)
- ~5GB VRAM (both models loaded)

### Key Dependencies
```
torch
transformers>=4.44.0
gradio
paddleocr
easyocr
ultralytics
```

## 🐛 Troubleshooting

### "Moondream caption error"
Fixed by using `2024-08-26` revision and `encode_image()` + `answer_question()` API.

### Flash Attention 2 error
Fixed by setting `attn_implementation="eager"` in model loading.

### Out of Memory
Both models use ~5GB VRAM total. If OOM occurs, edit `gradio_demo.py` to load only one model.

## 📝 Git Setup

```bash
# Current remote
git remote -v
# origin  https://github.com/corequaddev/lynx.git

# Commit changes
git add .
git commit -m "Add Parser Arena UI"
git push -u origin master
```

## 📜 License

Based on [Microsoft OmniParser](https://github.com/microsoft/OmniParser) - MIT License

---

*Built with 🔥 by Parser Arena Team*
