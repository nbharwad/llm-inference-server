import time
from typing import Any, Optional

import requests

from .base import BaseEngine, GenerationResult


class HTTPEngine(BaseEngine):
    """HTTP proxy engine that forwards requests to a backend vLLM server."""
    
    def __init__(
        self,
        base_url: str,
        model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        backend: str = "vllm",
        quantization: Optional[str] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.backend = backend
        self.quantization = quantization
    
    @property
    def port(self) -> int:
        """Extract port from base_url."""
        import re
        match = re.search(r":(\d+)", self.base_url)
        return int(match.group(1)) if match else 8000
    
    def generate(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> GenerationResult:
        """Generate via HTTP to backend server."""
        start_time = time.perf_counter()
        
        response = requests.post(
            f"{self.base_url}/generate",
            json={
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
            timeout=60.0,
        )
        response.raise_for_status()
        
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        data = response.json()
        
        tokens_generated = len(data.get("response", "").split())
        tokens_per_second = (tokens_generated / elapsed_ms * 1000) if elapsed_ms > 0 else 0
        
        return GenerationResult(
            text=data.get("response", ""),
            latency_ms=elapsed_ms,
            tokens_generated=tokens_generated,
            tokens_per_second=tokens_per_second,
            metadata={"backend": self.backend, "model": self.model_name},
        )
    
    def health(self) -> dict[str, Any]:
        """Check backend health."""
        try:
            response = requests.get(f"{self.base_url}/health", timeout=5.0)
            if response.status_code == 200:
                data = response.json()
                return {
                    "status": "ok",
                    "backend": self.backend,
                    "model": self.model_name,
                    "quantization": self.quantization,
                    "gpu_available": True,
                }
        except Exception:
            pass
        return {"status": "unavailable", "backend": self.backend}
