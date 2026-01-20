# GAI Group Assignment – FLUX Generation + Rating Web UI (LLM + ComfyUI + FastAPI)

This repository is **self-contained in code** (ComfyUI source is included), but **model weights are NOT included** to keep the repository small.

You will:
1) Clone this repo  
2) Download required model files (FLUX + encoders)  
3) Install Python environment  
4) Run **LLM server** (for prompt generation) + **ComfyUI** (for image generation) + **FastAPI backend** (web UI + orchestration)  
5) Open the web pages to generate and rate results

---

## 0) Repository Structure

- `ComfyUI/` – bundled ComfyUI source code
- `Project/server/` – backend (FastAPI) orchestrator
- `Project/web/` – frontend HTML pages
  - `setup.html` – generation setup page
  - `rate.html` – rating page
- `Project/workflow/flux_workflow_api.json` – workflow used by backend

---

## 1) Requirements

- Python **3.10+**
- Git
- (Recommended) NVIDIA GPU + CUDA (FLUX is heavy; CPU will be very slow)
- Disk space for models (several GB)

---

## 2) Download Models (Required)

### 2.1 Text encoders (we use this exact T5 file)

- `google_t5-v1_1-xxl_encoderonly-fp8_e4m3fn.safetensors`  *(T5 XXL encoder-only, FP8)*  
- `clip_l.safetensors`

### 2.2 FLUX diffusion model + VAE (must match workflow filenames)

Open and search filenames inside:
- `Project/workflow/flux_workflow_api.json`

Look for something like:
- `flux1-schnell-fp8-e4m3fn.safetensors` (diffusion model)
- `ae.safetensors` (VAE)

Download exactly the filenames referenced there.

> Note: Some FLUX files may require a HuggingFace login and accepting license terms.

---

## 3) Put Models into the Correct ComfyUI Folders

⚠️ Filenames must match exactly (case-sensitive).

Example layout (based on our workflow):

```text
ComfyUI/models/text_encoders/
  clip_l.safetensors
  google_t5-v1_1-xxl_encoderonly-fp8_e4m3fn.safetensors

ComfyUI/models/vae/
  ae.safetensors

ComfyUI/models/checkpoints/
  flux1-schnell-fp8-e4m3fn.safetensors
``` 

## 4) Environment Installation (Python)

We recommend separate virtual environments for:

ComfyUI

Backend

LLM server

### 4.1 Install ComfyUI environment
```bash
cd ComfyUI
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
# Install PyTorch first (choose the correct CUDA build for your machine):
# https://pytorch.org/get-started/locally/
# Example for CUDA 12.1:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
deactivate
cd ..
```

### 4.2 Install Backend environment
```bash
cd Project
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
# If Project/server/requirements.txt exists, prefer:
# pip install -r server/requirements.txt
pip install fastapi uvicorn requests python-multipart
deactivate
cd ..
```

### 4.3 Install LLM server environment (llama.cpp OpenAI-compatible)
```bash
python3 -m venv .venv_llm
source .venv_llm/bin/activate
pip install -U pip
pip install "llama-cpp-python[server]"
deactivate
```

## 5) Run the Project (3 Terminals)

Ports:
LLM server: 8081
ComfyUI: 8188
Backend: 8000
#### Terminal A — Start LLM server (prompt generation)
You must provide a local .gguf model file path.
```bash
source .venv_llm/bin/activate
python -m llama_cpp.server --host 127.0.0.1 --port 8081 --model /ABS/PATH/TO/model.gguf
```

#### Terminal B — Start ComfyUI (Flux image generation)
```bash
cd ComfyUI
source .venv/bin/activate
python main.py --listen 127.0.0.1 --port 8188
```

#### Terminal C — Start the backend server (FastAPI)
```bash
cd Project
source .venv/bin/activate
uvicorn server.app:app --host 127.0.0.1 --port 8000\
```

## 6) How to Use (Web UI)
Open in your browser:
Setup page:
http://127.0.0.1:8000/setup
Rating page:
http://127.0.0.1:8000/rate
Typical workflow:
Go to /setup
Configure parameters and click Generate
You will be redirected to /rate
Submit ratings (1–5)
