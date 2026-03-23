import time
from typing import Any

from .base import BaseEngine, GenerationResult


class MockEngine(BaseEngine):
    """Mock engine for development/testing without GPU."""
    
    backend = "mock"
    model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    
    def __init__(self, port: int = 8000):
        self._port = port
        self._responses = {
            "rag": "RAG combines retrieval with generation. First the system fetches relevant documents, then the language model answers using that context.",
            "langchain": "LangChain helps developers orchestrate LLM workflows such as prompt templates, tool calling, retrieval, and memory.",
            "transformer": "Transformers use self-attention to weigh relationships between tokens, which makes them strong at understanding context.",
            "quantization": "Model quantization reduces numeric precision, which lowers memory usage and can improve inference speed at the cost of some quality.",
            "default": "This is a mock response for development. Run with vLLM backend on a Linux GPU environment for real inference.",
        }
    
    @property
    def port(self) -> int:
        return self._port
    
    def generate(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> GenerationResult:
        """Generate mock response."""
        start_time = time.perf_counter()
        
        prompt_lower = prompt.lower()
        for key, response in self._responses.items():
            if key in prompt_lower:
                text = response
                break
        else:
            text = self._responses["default"]
        
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        tokens = len(text.split())
        
        return GenerationResult(
            text=text,
            latency_ms=elapsed_ms,
            tokens_generated=tokens,
            tokens_per_second=tokens / elapsed_ms * 1000 if elapsed_ms > 0 else 0,
            gpu_memory_gb=1.2,
            metadata={"mode": "mock"},
        )
    
    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "backend": self.backend,
            "model": self.model_name,
            "gpu_available": False,
        }
