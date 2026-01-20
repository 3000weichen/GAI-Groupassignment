import copy
import json
from pathlib import Path
from typing import Any, Dict, Optional, List

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from .llm_adapter import OpenAICompatibleAdapter
from .prompt_engine import PromptEngine, build_logo_constraints
from .comfy_client import ComfyClient


# === workflow API JSON 路径（推荐相对根目录）===
WORKFLOW_PATH = Path("workflow/flux_workflow_api.json")

# === 节点 ID（来自你贴的 JSON）===
POS_NODE = "40"
NEG_NODE = "41"
LATENT_NODE = "39"
SAMPLER_NODE = "31"

# === ComfyUI 输出目录（按你实际路径）===
COMFY_OUTPUT_DIR = Path("/vol/home/s3990788/GAI/GroupAssignment/ComfyUI/output")

app = FastAPI()
llm = OpenAICompatibleAdapter(
    base_url="http://127.0.0.1:8081/v1",  # 你LLM server的地址（同一台机器就用127.0.0.1）
    model="gpt-3.5-turbo"                 # 兼容字段，随便填常见值通常也行
)
engine = PromptEngine(llm=llm)
comfy = ComfyClient(base_url="http://127.0.0.1:8188")

# 静态网页目录（放 web/index.html）
app.mount("/static", StaticFiles(directory="web"), name="static")


# ====== 用户偏好与最新结果（用于评分闭环）======
USER_PREF = {
    "tags": {"minimal": 2.0, "geometric": 1.0},  # 初始偏好
    "avoid": {}
}
LAST_RESULTS: Optional[Dict[str, Any]] = None


def load_workflow() -> Dict[str, Any]:
    if not WORKFLOW_PATH.exists():
        raise FileNotFoundError(f"Missing workflow: {WORKFLOW_PATH.resolve()}")
    return json.loads(WORKFLOW_PATH.read_text(encoding="utf-8"))


def apply_to_workflow(
    wf: Dict[str, Any],
    pos_clip_l: str,
    pos_t5: str,
    neg_clip_l: str,
    neg_t5: str,
    seed: int,
    steps: int,
    cfg: float,
    latent_w: int,
    latent_h: int,
) -> Dict[str, Any]:
    g = copy.deepcopy(wf)

    # prompts
    g[POS_NODE]["inputs"]["clip_l"] = pos_clip_l
    g[POS_NODE]["inputs"]["t5xxl"] = pos_t5
    g[NEG_NODE]["inputs"]["clip_l"] = neg_clip_l
    g[NEG_NODE]["inputs"]["t5xxl"] = neg_t5

    # sampler params
    g[SAMPLER_NODE]["inputs"]["seed"] = seed
    g[SAMPLER_NODE]["inputs"]["steps"] = steps
    g[SAMPLER_NODE]["inputs"]["cfg"] = cfg

    # latent size (EmptyFlux2LatentImage 会 /2)
    g[LATENT_NODE]["inputs"]["width"] = latent_w
    g[LATENT_NODE]["inputs"]["height"] = latent_h

    return g


class BatchReq(BaseModel):
    idea: str
    text: Optional[str] = None

    n_candidates: int = Field(default=4, ge=1, le=12)
    n_images_each: int = Field(default=2, ge=1, le=8)

    out_width: int = Field(default=512, ge=128, le=1024)
    out_height: int = Field(default=512, ge=128, le=1024)

    seed_base: int = Field(default=12345, ge=0, le=2_000_000_000)
    steps: int = Field(default=4, ge=1, le=30)
    cfg: float = Field(default=1.0, ge=0.0, le=20.0)


@app.get("/setup")
def setup_page():
    return FileResponse("web/setup.html")

@app.get("/rate")
def rate_page():
    return FileResponse("web/rate.html")

@app.get("/")
def home():
    # 默认进入设置页
    return FileResponse("web/setup.html")

@app.get("/llm/ping")
def llm_ping():
    try:
        out = llm.generate(system="Return ONLY JSON.", user='{"ping":true}', n=1)[0]
        return {"ok": True, "raw": out[:200]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/image/{filename}")
def get_image(filename: str):
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    p = COMFY_OUTPUT_DIR / filename
    if not p.exists():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(str(p), media_type="image/png")


@app.get("/gallery/latest")
def gallery_latest():
    global LAST_RESULTS
    if LAST_RESULTS is None:
        return {"items": [], "message": "No results yet. Call /generate_batch first.", "preferences": USER_PREF}

    items = []
    for item in LAST_RESULTS["results"]:
        cand = item["candidate"]
        cand_name = cand.get("name", "")
        tags = cand.get("style_tags", [])
        for run in item.get("runs", []):
            seed = run.get("seed")
            for im in run.get("images", []):
                fn = im.get("filename")
                url = im.get("url") or (f"/image/{fn}" if fn else None)
                if fn and url:
                    items.append({
                        "filename": fn,
                        "url": url,
                        "candidate_name": cand_name,
                        "style_tags": tags,
                        "seed": seed
                    })

    return {"items": items, "count": len(items), "preferences": USER_PREF}


@app.post("/generate_batch")
def generate_batch(req: BatchReq):
    global LAST_RESULTS

    try:
        wf = load_workflow()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    constraints = build_logo_constraints(
        text=req.text,
        width=req.out_width,
        height=req.out_height,
        monochrome=True,
        no_gradient=True,
        no_shadow=True,
        font_style="modern sans-serif",
    )

    # ✅ 使用全局偏好（评分后会更新）
    preferences = USER_PREF

    cands = engine.generate_candidates(
        idea=req.idea,
        constraints=constraints,
        preferences=preferences,
        n=req.n_candidates,
        seed=req.seed_base,
    )

    latent_w = req.out_width * 2
    latent_h = req.out_height * 2

    results = []
    for ci, c in enumerate(cands):
        runs = []
        for j in range(req.n_images_each):
            seed = req.seed_base + ci * 1000 + j
            graph = apply_to_workflow(
                wf=wf,
                pos_clip_l=c.clip_l,
                pos_t5=c.t5xxl,
                neg_clip_l=c.negative_clip_l,
                neg_t5=c.negative_t5xxl,
                seed=seed,
                steps=req.steps,
                cfg=req.cfg,
                latent_w=latent_w,
                latent_h=latent_h,
            )
            try:
                pid = comfy.submit_prompt(graph)
                hist = comfy.wait_history(pid, timeout_s=600)
                images = comfy.extract_images(hist)
                for im in images:
                    im["url"] = f"/image/{im['filename']}"
                runs.append({"seed": seed, "prompt_id": pid, "images": images})
            except Exception as e:
                runs.append({"seed": seed, "error": str(e), "images": []})

        results.append({"candidate": c.to_dict(), "runs": runs})

    # ✅ 保存本轮结果，供 gallery / feedback 使用
    LAST_RESULTS = {"results": results}

    return {
        "idea": req.idea,
        "text": req.text,
        "out_width": req.out_width,
        "out_height": req.out_height,
        "latent_width": latent_w,
        "latent_height": latent_h,
        "n_candidates": req.n_candidates,
        "n_images_each": req.n_images_each,
        "preferences": USER_PREF,
        "results": results,
    }


# ---------- 评分接口（HTML 的“提交评分”会用到）----------

class RatedItem(BaseModel):
    filename: str
    rating: int = Field(ge=1, le=5)

class FeedbackRatingsReq(BaseModel):
    ratings: List[RatedItem]

@app.post("/feedback_ratings")
def feedback_ratings(req: FeedbackRatingsReq):
    global USER_PREF, LAST_RESULTS
    if LAST_RESULTS is None:
        raise HTTPException(status_code=400, detail="No previous results. Generate images first.")

    # filename -> style_tags
    file_to_tags: Dict[str, List[str]] = {}
    for item in LAST_RESULTS["results"]:
        tags = item["candidate"].get("style_tags", [])
        for run in item.get("runs", []):
            for im in run.get("images", []):
                fn = im.get("filename")
                if fn:
                    file_to_tags[fn] = tags

    alpha = 0.6
    for r in req.ratings:
        tags = file_to_tags.get(r.filename)
        if not tags:
            continue
        delta = (int(r.rating) - 3) * alpha
        for t in tags:
            USER_PREF["tags"][t] = float(USER_PREF["tags"].get(t, 0.0)) + delta
            if USER_PREF["tags"][t] < -2.0:
                USER_PREF["avoid"][t] = float(USER_PREF["avoid"].get(t, 0.0)) + 0.5

    # clamp
    for t, w in list(USER_PREF["tags"].items()):
        USER_PREF["tags"][t] = max(min(float(w), 10.0), -5.0)

    return {"message": "ok", "preferences": USER_PREF}
