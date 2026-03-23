from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class PromptRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="User prompt to generate from.")
    max_tokens: int = Field(default=200, ge=1, le=2048)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    routing: Optional[Literal["auto", "force_quantized", "force_full"]] = "auto"


class RoutingInfo(BaseModel):
    model_used: str
    routing_reason: Literal["simple_query", "complex_query", "forced"]


class GenerateResponse(BaseModel):
    prompt: str
    response: str
    model_used: str
    routing_reason: str
    latency_ms: float
    tokens_generated: int
    tokens_per_second: float
    gpu_memory_used_gb: Optional[float] = None
    backend: str = "auto"


class HealthResponse(BaseModel):
    status: str
    backend: str
    model: str
    quantization: Optional[str] = None
    gpu_available: bool


class GPUMetrics(BaseModel):
    gpu_name: str
    memory_used_gb: float
    memory_total_gb: float
    utilization_percent: float


class BenchmarkResult(BaseModel):
    model_type: str
    backend: str
    requests: int
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    min_latency_ms: float
    max_latency_ms: float
    throughput_req_per_sec: float
    avg_tokens_per_second: float
    gpu_memory_used_gb: float
    error: Optional[str] = None


class BenchmarkComparison(BaseModel):
    full_precision: BenchmarkResult
    fp16: BenchmarkResult
    quantized: BenchmarkResult
    summary: dict[str, Any]
