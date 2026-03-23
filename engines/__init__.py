from .base import BaseEngine, GenerationResult
from .http_engine import HTTPEngine
from .mock_engine import MockEngine


def get_engine(
    backend: str = "http",
    port: int = 8000,
    base_url: str = "http://127.0.0.1:8000",
    model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    quantization: str = None,
) -> BaseEngine:
    """Factory function to get an engine instance."""
    if backend == "mock":
        return MockEngine(port=port)
    return HTTPEngine(
        base_url=base_url,
        model_name=model_name,
        backend=backend,
        quantization=quantization,
    )
