import time
import uuid
import requests
from typing import Any, Dict, List


class ComfyClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8188", timeout: int = 30):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def submit_prompt(self, prompt_graph: Dict[str, Any]) -> str:
        payload = {"prompt": prompt_graph, "client_id": str(uuid.uuid4())}
        r = requests.post(f"{self.base_url}/prompt", json=payload, timeout=self.timeout)
        r.raise_for_status()
        return r.json()["prompt_id"]

    def wait_history(self, prompt_id: str, timeout_s: int = 600, poll_s: float = 0.5) -> Dict[str, Any]:
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            r = requests.get(f"{self.base_url}/history/{prompt_id}", timeout=self.timeout)
            r.raise_for_status()
            hist = r.json()
            if prompt_id in hist:
                return hist[prompt_id]
            time.sleep(poll_s)
        raise TimeoutError(f"Timeout waiting for ComfyUI history: {prompt_id}")

    @staticmethod
    def extract_images(history_item: Dict[str, Any]) -> List[Dict[str, str]]:
        out = []
        outputs = history_item.get("outputs", {})
        for _, node_out in outputs.items():
            for im in node_out.get("images", []):
                if isinstance(im, dict) and "filename" in im:
                    out.append({
                        "filename": im.get("filename", ""),
                        "subfolder": im.get("subfolder", ""),
                        "type": im.get("type", "output"),
                    })
        return out
