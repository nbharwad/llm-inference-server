from abc import ABC, abstractmethod
from typing import Any, Optional
from dataclasses import dataclass


@dataclass
class GenerationResult:
    text: str
    latency_ms: float
    tokens_generated: int
    tokens_per_second: float
    gpu_memory_gb: Optional[float] = None
    metadata: dict[str, Any] = None


class BaseEngine(ABC):
    """Abstract base class for LLM inference engines."""
    
    backend: str = "base"
    model_name: str = ""
    
    @abstractmethod
    def generate(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> GenerationResult:
        """Generate text from prompt."""
        pass
    
    @abstractmethod
    def health(self) -> dict[str, Any]:
        """Return health status."""
        pass
    
    @property
    @abstractmethod
    def port(self) -> int:
        """Return the port this engine serves on."""
        pass
