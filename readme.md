## 需要同時運行的 3 個服務（都在學校電腦上）

> 目的：讓「LLM 生成 prompts → ComfyUI/FLUX 出圖 → Web 介面預覽/評分」整個 pipeline 在學校電腦上跑起來。

---

### 1) LLM Server（`llama_cpp.server`）

**作用**：生成風格/提示詞（`PromptEngine` 會呼叫它）

**啟動（在學校電腦）**
```python
source /vol/home/s3990788/GAI/GroupAssignment/ComfyUI/.venv/bin/activate

python -m llama_cpp.server \
  --model ~/models/llm/qwen2.5-3b-instruct-q4_k_m.gguf \
  --host 127.0.0.1 --port 8081 \
  --n_ctx 4096 --n_threads 8
```
### 2)  ComfyUI（含 FLUX workflow）
```python
cd /vol/home/s3990788/GAI/GroupAssignment/ComfyUI
source .venv/bin/activate

python main.py --listen 127.0.0.1 --port 8188
```

### 3) Web/Backend（FastAPI app.py）
```python
source ComfyUI/.venv/bin/activate
cd /vol/home/s3990788/GAI/GroupAssignment/Project


uvicorn server.app:app --host 127.0.0.1 --port 8000
``` 
