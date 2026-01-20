# prompt_engine.py
# -*- coding: utf-8 -*-
"""
Prompt Engine for FLUX (ComfyUI: DualCLIPLoader + CLIPTextEncodeFlux)

目标 (Goal):
- 输入用户“想法/约束/偏好”，输出多个可选的 prompt 候选（结构化）：
  - clip_l: 短关键词（<=77 tokens，偏风格/标签）
  - t5xxl: 长描述（自然语言，偏内容/约束）
  - negative_clip_l / negative_t5xxl
  - meta: style_tags / recommended params 等

特点 (Key ideas):
- 不依赖外部 LLM 也能工作：基于模板 + 风格库生成多候选
- 可选接入 LLM：实现 LLMAdapter 接口即可（你们可在作业中替换成真实 LLM）
- 支持 feedback 偏好：preferences 中的标签权重会影响生成风格与约束

适配你们作业场景：
- “用户输入想法 -> 系统生成多个风格化提示词 -> 用户选择 -> Flux 出图 -> 评分 -> 反馈 -> 下一轮更贴合”

Usage:
    engine = PromptEngine()
    cands = engine.generate_candidates(
        idea="Minimal coffee shop logo icon, bean and cup, warm modern style, black and white",
        constraints={"text": "BEAN CUP", "monochrome": True, "no_gradient": True},
        preferences={"tags": {"minimal": 2.0, "geometric": 1.5}},
        n=6,
        seed=42
    )
    # cands[i].clip_l / cands[i].t5xxl / cands[i].negative_...

Note:
- FLUX 文生图里，文字 (text on image) 拼写不稳定；本引擎会加入“提高稳定性”的约束句式。
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple
import random
import re


# -----------------------------
# Data structures
# -----------------------------

@dataclass
class PromptCandidate:
    """One candidate prompt pack for CLIPTextEncodeFlux."""
    name: str
    clip_l: str
    t5xxl: str
    negative_clip_l: str
    negative_t5xxl: str
    style_tags: List[str]
    recommended_params: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# -----------------------------
# Optional LLM adapter interface
# -----------------------------

class LLMAdapter:
    """
    Optional: plug in a real LLM (OpenAI / local) by implementing this interface.
    For the assignment, you can keep it None and rely on templates.
    """
    def generate(self, system: str, user: str, n: int = 1, seed: Optional[int] = None) -> List[str]:
        raise NotImplementedError


# -----------------------------
# Prompt Engine
# -----------------------------

class PromptEngine:
    def __init__(self, llm: Optional[LLMAdapter] = None):
        self.llm = llm

        # A small style library (可扩展)
        # 每个 style 给：clip_l tags + t5xxl 风格句子 + negative 侧重点
        self.style_bank = [
            {
                "name": "Minimal Geometric Mark",
                "tags": ["minimal", "geometric", "flat_vector", "monochrome", "logo"],
                "clip_l": [
                    "minimal logo", "geometric", "flat vector", "monochrome",
                    "black and white", "clean lines", "negative space",
                    "centered", "crisp edges", "high contrast", "simple shapes"
                ],
                "t5xxl_style": [
                    "Flat vector style with clean geometric shapes.",
                    "Use negative space cleverly and keep the design extremely minimal.",
                    "Centered composition, readable at small icon size."
                ],
                "neg_focus": ["no photo", "no 3d", "no gradient", "no texture", "no clutter"]
            },
            {
                "name": "Bold Silhouette Icon",
                "tags": ["bold", "silhouette", "icon", "monochrome", "logo"],
                "clip_l": [
                    "bold silhouette", "minimal icon", "black and white", "high contrast",
                    "solid shapes", "simple", "clean", "logo mark", "centered"
                ],
                "t5xxl_style": [
                    "Use bold solid silhouettes rather than thin lines.",
                    "Keep shapes simple and iconic with strong contrast."
                ],
                "neg_focus": ["no thin messy lines", "no shading", "no background scene"]
            },
            {
                "name": "Line Art Modern",
                "tags": ["line_art", "modern", "outline", "monochrome", "logo"],
                "clip_l": [
                    "line art", "outline", "modern", "minimal", "monochrome",
                    "consistent stroke", "clean curves", "simple logo", "centered"
                ],
                "t5xxl_style": [
                    "Simple line art with consistent stroke width.",
                    "Modern outline design, clean curves and balanced spacing."
                ],
                "neg_focus": ["no uneven stroke", "no noisy edges", "no sketchy pencil"]
            },
            {
                "name": "Badge Emblem",
                "tags": ["badge", "emblem", "stamp", "logo", "monochrome"],
                "clip_l": [
                    "badge logo", "emblem", "stamp", "minimal", "black and white",
                    "circular mark", "clean typography", "centered", "high contrast"
                ],
                "t5xxl_style": [
                    "Design as a simple badge/emblem mark with a clean border.",
                    "Keep everything minimal and highly readable."
                ],
                "neg_focus": ["no ornate details", "no complex illustration"]
            },
        ]

        # Default negative (通用反向约束)
        self.default_negative_clip_l = (
            "photo, realistic, 3d render, gradient, shadow, texture, glossy, "
            "color, multicolor, cluttered, complex background, "
            "watermark, signature, logo mockup, blurry, low quality"
        )
        self.default_negative_t5xxl = (
            "Avoid photorealistic images, 3D renders, gradients, shading, shadows, textures, and any colors. "
            "Avoid clutter, complex backgrounds, and extra objects. "
            "No watermark, no signature, no frame."
        )

    # -----------------------------
    # Public API
    # -----------------------------

    def generate_candidates(
        self,
        idea: str,
        constraints: Optional[Dict[str, Any]] = None,
        preferences: Optional[Dict[str, Any]] = None,
        n: int = 6,
        seed: Optional[int] = None
    ) -> List[PromptCandidate]:
        """
        Generate N prompt candidates.
        - idea: 用户想法（原始输入）
        - constraints: 结构化约束，如 {"text":"BEAN CUP","monochrome":True,"no_gradient":True}
        - preferences: 偏好，如 {"tags":{"minimal":2.0,"geometric":1.5},"avoid":{"badge":1.0}}
        """
        print("[LLM] using llm branch...")
        constraints = constraints or {}
        preferences = preferences or {}

        rng = random.Random(seed)

        if self.llm is not None:
            cands = self._llm_generate_structured(
                idea=idea, constraints=constraints, preferences=preferences, n=n, seed=seed
            )
            # 兜底：LLM 失败就回退到模板
            if cands:
                return cands

        # 否则走模板
        styles = self._pick_styles(preferences=preferences, n=n, rng=rng)
        candidates = [
            self._build_candidate(i, st, idea, constraints, preferences, rng)
            for i, st in enumerate(styles)
        ]
        return candidates

    
    # -----------------------------
    # Internal helpers
    # -----------------------------

    def _pick_styles(self, preferences: Dict[str, Any], n: int, rng: random.Random) -> List[Dict[str, Any]]:
        """
        Choose style configs influenced by preferences.tags weights.
        """
        tag_weights: Dict[str, float] = (preferences.get("tags") or {})
        avoid_weights: Dict[str, float] = (preferences.get("avoid") or {})

        # score each style
        scored: List[Tuple[float, Dict[str, Any]]] = []
        for st in self.style_bank:
            score = 1.0
            for t in st["tags"]:
                score += float(tag_weights.get(t, 0.0))
                score -= float(avoid_weights.get(t, 0.0))
            scored.append((max(score, 0.05), st))

        # sample without replacement with weights
        picked: List[Dict[str, Any]] = []
        pool = scored[:]
        for _ in range(n):
            if not pool:
                break
            total = sum(w for w, _ in pool)
            r = rng.random() * total
            acc = 0.0
            for j, (w, st) in enumerate(pool):
                acc += w
                if acc >= r:
                    picked.append(st)
                    pool.pop(j)
                    break

        # if still short, fill randomly
        while len(picked) < n:
            picked.append(rng.choice(self.style_bank))
        return picked

    def _build_candidate(
        self,
        idx: int,
        style: Dict[str, Any],
        idea: str,
        constraints: Dict[str, Any],
        preferences: Dict[str, Any],
        rng: random.Random
    ) -> PromptCandidate:
        """
        Build one prompt pack using templates.
        """
        # Parse constraints
        brand_text = constraints.get("text")  # e.g., "BEAN CUP"
        monochrome = bool(constraints.get("monochrome", True))
        no_gradient = bool(constraints.get("no_gradient", True))
        no_shadow = bool(constraints.get("no_shadow", True))
        font_style = constraints.get("font_style", "modern sans-serif")  # default
        include_text = bool(brand_text)

        # Extract possible subject keywords from idea (light heuristic)
        # e.g., "bean and cup"
        subject_hint = self._sanitize_sentence(idea.strip())

        # clip_l: choose 10-14 tags
        clip_tags = style["clip_l"][:]
        rng.shuffle(clip_tags)
        clip_l = ", ".join(clip_tags[:12])

        # Add typography tag if needed
        if include_text:
            clip_l = clip_l + ", brand wordmark, clean typography, sans-serif"

        # t5xxl: long natural language
        base_lines = []
        base_lines.append(f"Design a logo icon based on the idea: {subject_hint}.")
        base_lines.extend(style["t5xxl_style"])

        if monochrome:
            base_lines.append("Strictly monochrome black and white only.")
        if no_gradient:
            base_lines.append("No gradients.")
        if no_shadow:
            base_lines.append("No shadows and no shading.")
        base_lines.append("No textures, no photo realism, no background scene.")

        # Add text requirement (文字)
        if include_text:
            clean_text = self._normalize_brand_text(str(brand_text))
            # 提高拼写稳定性：短、全大写、重复强调
            base_lines.append(f'Add the text "{clean_text}" as a clean wordmark under the icon.')
            base_lines.append(f"Use {font_style} typography with balanced kerning and centered alignment.")
            base_lines.append(f'The logo must clearly read: "{clean_text}".')
            base_lines.append("Make the text large enough to be readable.")

        # Add preference hints (optional)
        pref_tags = list((preferences.get("tags") or {}).keys())
        if pref_tags:
            top_pref = self._top_k_tags(preferences.get("tags") or {}, k=4)
            base_lines.append("User preference emphasis: " + ", ".join(top_pref) + ".")

        t5xxl = " ".join(base_lines)

        # Negative prompts
        neg_clip_parts = [self.default_negative_clip_l]
        neg_t5_parts = [self.default_negative_t5xxl]

        # style-specific negative focus
        neg_focus = style.get("neg_focus", [])
        if neg_focus:
            neg_clip_parts.append(", ".join(neg_focus))
            neg_t5_parts.append(
                "Avoid: " + ", ".join(neg_focus).replace("no ", "").replace(",", ", ") + "."
            )

        if include_text:
            neg_clip_parts.append("misspelled text, random letters, unreadable typography")
            neg_t5_parts.append(
                "Avoid distorted or misspelled text, random characters, messy kerning, and unreadable typography."
            )
        else:
            neg_clip_parts.append("text, letters, words")

        negative_clip_l = ", ".join([p for p in neg_clip_parts if p])
        negative_t5xxl = " ".join([p for p in neg_t5_parts if p])

        # Recommended params (for your pipeline)
        recommended = {
            "steps": int(constraints.get("steps", 4)),          # FLUX schnell
            "width": int(constraints.get("width", 512)),
            "height": int(constraints.get("height", 512)),
            "guidance": float(constraints.get("guidance", 3.5)),
            "cfg": float(constraints.get("cfg", 1.0)),
        }

        return PromptCandidate(
            name=f"{idx+1:02d}-{style['name']}",
            clip_l=clip_l,
            t5xxl=t5xxl,
            negative_clip_l=negative_clip_l,
            negative_t5xxl=negative_t5xxl,
            style_tags=list(style["tags"]),
            recommended_params=recommended
        )
        
    def _llm_generate_structured(self, idea, constraints, preferences, n, seed):
        import json, random, re

        system = (
            "You are a prompt designer for FLUX logo/icon text-to-image.\n"
            "Return ONLY valid JSON. No markdown. No extra text.\n"
            "You must follow the required schema exactly.\n"
        )

        user = (
            f"User idea: {idea}\n"
            f"Constraints: {constraints}\n"
            f"Preferences: {preferences}\n\n"
            f"Generate {n} diverse style configs for logo/icon prompts.\n"
            f"Return JSON with this exact schema:\n"
            f'{{"styles":[{{'
            f'"name":"short name",'
            f'"tags":["tag1","tag2"],'
            f'"clip_l":["keyword1","keyword2"],'
            f'"t5xxl_style":["sentence1","sentence2"],'
            f'"neg_focus":["no photo","no 3d"]'
            f'}}]}}\n'
            f"Rules:\n"
            f"- tags: 3~6 snake_case tags\n"
            f"- clip_l: 8~14 short keyword phrases (no long sentences)\n"
            f"- t5xxl_style: 2~4 short sentences (logo constraints, composition)\n"
            f"- neg_focus: 3~8 items starting with 'no ...'\n"
        )

        outs = self.llm.generate(system=system, user=user, n=1, seed=seed)
        if not outs:
            return []

        txt = outs[0].strip()
        txt = re.sub(r"^```json\s*", "", txt)
        txt = re.sub(r"^```\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt).strip()

        try:
            obj = json.loads(txt)
            styles = obj.get("styles", [])
            if not isinstance(styles, list) or len(styles) == 0:
                return []
        except Exception:
            return []

        rng = random.Random(seed)
        cands = []
        for i, st in enumerate(styles[:n]):
            if not isinstance(st, dict):
                continue
            if not st.get("name") or not st.get("tags") or not st.get("clip_l") or not st.get("t5xxl_style"):
                continue

            style_cfg = {
                "name": st["name"],
                "tags": st["tags"],
                "clip_l": st["clip_l"],
                "t5xxl_style": st["t5xxl_style"],
                "neg_focus": st.get("neg_focus", []),
            }
            cands.append(self._build_candidate(i, style_cfg, idea, constraints, preferences, rng))

        return cands


    def _llm_polish(
        self,
        candidates: List[PromptCandidate],
        idea: str,
        constraints: Dict[str, Any],
        rng: random.Random
    ) -> List[PromptCandidate]:
        """
        Optional: let LLM polish text but keep structure.
        We only allow it to rewrite t5xxl / negative_t5xxl mildly.
        """
        system = (
            "You are a prompt engineer for FLUX text-to-image. "
            "Return concise, clear English prompts suitable for logo/icon generation. "
            "Do NOT add extra fields; rewrite only the given text."
        )
        polished: List[PromptCandidate] = []
        for c in candidates:
            user = (
                f"Original idea: {idea}\n"
                f"Constraints: {constraints}\n\n"
                f"[clip_l]\n{c.clip_l}\n\n"
                f"[t5xxl]\n{c.t5xxl}\n\n"
                f"[negative_t5xxl]\n{c.negative_t5xxl}\n\n"
                "Rewrite [t5xxl] and [negative_t5xxl] to be clearer and more effective, "
                "keeping all constraints (monochrome, no gradients, typography, exact text). "
                "Keep it short."
            )
            outs = self.llm.generate(system=system, user=user, n=1, seed=rng.randint(0, 10**9))
            text = outs[0] if outs else ""

            # A simple parser: expect it returns two blocks
            new_t5, new_neg_t5 = self._parse_llm_polish(text, fallback_t5=c.t5xxl, fallback_neg=c.negative_t5xxl)

            polished.append(PromptCandidate(
                name=c.name,
                clip_l=c.clip_l,
                t5xxl=new_t5,
                negative_clip_l=c.negative_clip_l,
                negative_t5xxl=new_neg_t5,
                style_tags=c.style_tags,
                recommended_params=c.recommended_params
            ))
        return polished

    @staticmethod
    def _parse_llm_polish(text: str, fallback_t5: str, fallback_neg: str) -> Tuple[str, str]:
        """
        Parse LLM output.
        Accept formats like:
            t5xxl: ...
            negative_t5xxl: ...
        """
        if not text.strip():
            return fallback_t5, fallback_neg

        t5 = None
        neg = None
        # Try labeled parsing
        m1 = re.search(r"(t5xxl\s*:)(.*?)(negative_t5xxl\s*:)", text, flags=re.IGNORECASE | re.DOTALL)
        m2 = re.search(r"(negative_t5xxl\s*:)(.*)$", text, flags=re.IGNORECASE | re.DOTALL)
        if m1 and m2:
            t5 = m1.group(2).strip()
            neg = m2.group(2).strip()
        else:
            # fallback: split by a blank line
            parts = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
            if len(parts) >= 2:
                t5, neg = parts[0], parts[1]

        return (t5 or fallback_t5), (neg or fallback_neg)

    @staticmethod
    def _sanitize_sentence(s: str) -> str:
        # Remove weird quotes/newlines; keep it short
        s = re.sub(r"\s+", " ", s).strip()
        s = s.replace('"', "'")
        return s[:300]

    @staticmethod
    def _normalize_brand_text(t: str) -> str:
        # Make it short and stable for image models
        t = t.strip()
        t = re.sub(r"\s+", " ", t)
        # Prefer uppercase for stability
        t = t.upper()
        # Avoid problematic symbols (optional): replace & with AND
        t = t.replace("&", " AND ")
        t = re.sub(r"\s+", " ", t).strip()
        # Keep length reasonable
        return t[:20]

    @staticmethod
    def _top_k_tags(tag_weights: Dict[str, float], k: int = 4) -> List[str]:
        items = sorted(tag_weights.items(), key=lambda kv: float(kv[1]), reverse=True)
        return [t for t, _ in items[:k]]


# -----------------------------
# Convenience function (optional)
# -----------------------------

def build_logo_constraints(
    text: Optional[str] = None,
    width: int = 512,
    height: int = 512,
    monochrome: bool = True,
    no_gradient: bool = True,
    no_shadow: bool = True,
    font_style: str = "modern sans-serif",
) -> Dict[str, Any]:
    """
    Helper to build constraints for a typical monochrome logo task.
    """
    c: Dict[str, Any] = {
        "width": width,
        "height": height,
        "monochrome": monochrome,
        "no_gradient": no_gradient,
        "no_shadow": no_shadow,
        "font_style": font_style,
        "steps": 4,
        "guidance": 3.5,
        "cfg": 1.0,
    }
    if text:
        c["text"] = text
    return c
