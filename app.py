import os
import time
from contextlib import asynccontextmanager
from typing import Any, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from models import (
    BenchmarkComparison,
    BenchmarkResult,
    GenerateResponse,
    GPUMetrics,
    HealthResponse,
    PromptRequest,
)
from router import QueryClassifier, QueryComplexity
from engines import BaseEngine, HTTPEngine, MockEngine
from monitoring import GPUMemoryTracker

MODEL_NAME = os.getenv("MODEL_NAME", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
FULL_PRECISION_URL = os.getenv("FULL_PRECISION_URL", "http://127.0.0.1:8000")
FP16_URL = os.getenv("FP16_URL", "http://127.0.0.1:8001")
QUANTIZED_URL = os.getenv("QUANTIZED_URL", "http://127.0.0.1:8002")
MOCK_MODE = os.getenv("MOCK_MODE", "false").lower() == "true"


class ModelRouter:
    """Routes requests to appropriate model based on query complexity."""
    
    def __init__(self):
        self.classifier = QueryClassifier()
        
        if MOCK_MODE:
            self.full_precision = MockEngine(port=8000)
            self.fp16 = MockEngine(port=8001)
            self.quantized = MockEngine(port=8002)
        else:
            self.full_precision = HTTPEngine(base_url=FULL_PRECISION_URL, model_name=MODEL_NAME, backend="vllm-full", quantization=None)
            self.fp16 = HTTPEngine(base_url=FP16_URL, model_name=MODEL_NAME, backend="vllm-fp16", quantization=None)
            self.quantized = HTTPEngine(base_url=QUANTIZED_URL, model_name=MODEL_NAME, backend="vllm-quantized", quantization="int8")
    
    def route(
        self,
        prompt: str,
        forced_routing: Optional[Literal["auto", "force_quantized", "force_full"]] = None,
    ) -> tuple[BaseEngine, str]:
        """Route request to appropriate engine."""
        if forced_routing == "force_quantized":
            return self.quantized, "forced"
        if forced_routing == "force_full":
            return self.full_precision, "forced"
        
        complexity = self.classifier.classify(prompt)
        
        if complexity == QueryComplexity.SIMPLE:
            return self.quantized, self.classifier.get_routing_reason(complexity)
        return self.full_precision, self.classifier.get_routing_reason(complexity)
    
    def health_check(self) -> dict[str, Any]:
        """Check health of all backends."""
        return {
            "full_precision": self.full_precision.health(),
            "fp16": self.fp16.health(),
            "quantized": self.quantized.health(),
        }


gpu_tracker = GPUMemoryTracker()
router_instance = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global router_instance
    router_instance = ModelRouter()
    yield


app = FastAPI(
    title="LLM Inference Server",
    description="Production-grade LLM inference with intelligent routing between quantized and full-precision models",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["meta"])
def root() -> dict[str, str]:
    return {"message": "LLM Inference Server is running", "version": "1.0.0"}


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health() -> HealthResponse:
    if router_instance is None:
        return HealthResponse(
            status="starting",
            backend="auto",
            model=MODEL_NAME,
            gpu_available=False,
        )
    
    health_check = router_instance.health_check()
    
    return HealthResponse(
        status="ok",
        backend="auto",
        model=MODEL_NAME,
        gpu_available=health_check["quantized"].get("gpu_available", False),
    )


@app.post("/generate", response_model=GenerateResponse, tags=["inference"])
def generate(request: PromptRequest) -> GenerateResponse:
    if router_instance is None:
        raise HTTPException(status_code=503, detail="Server not initialized")
    
    engine, routing_reason = router_instance.route(
        prompt=request.prompt,
        forced_routing=request.routing,
    )
    
    start_time = time.perf_counter()
    
    try:
        result = engine.generate(
            prompt=request.prompt,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e
    
    latency_ms = (time.perf_counter() - start_time) * 1000
    
    gpu_metrics = gpu_tracker.get_metrics()
    
    return GenerateResponse(
        prompt=request.prompt,
        response=result.text,
        model_used=engine.model_name,
        routing_reason=routing_reason,
        latency_ms=round(latency_ms, 2),
        tokens_generated=result.tokens_generated,
        tokens_per_second=round(result.tokens_per_second, 2),
        gpu_memory_used_gb=gpu_metrics.get("memory_used_gb"),
        backend=engine.backend,
    )


@app.get("/gpu/metrics", response_model=GPUMetrics, tags=["monitoring"])
def gpu_metrics() -> GPUMetrics:
    metrics = gpu_tracker.get_metrics()
    
    return GPUMetrics(
        gpu_name=metrics.get("gpu_name", "Unknown"),
        memory_used_gb=metrics.get("memory_used_gb", 0.0),
        memory_total_gb=metrics.get("memory_total_gb", 0.0),
        utilization_percent=metrics.get("utilization_percent", 0.0),
    )


@app.get("/benchmark", response_model=BenchmarkComparison, tags=["benchmark"])
def run_benchmark(
    n_requests: int = 20,
    full_url: str = FULL_PRECISION_URL,
    fp16_url: str = FP16_URL,
    quantized_url: str = QUANTIZED_URL,
) -> BenchmarkComparison:
    if router_instance is None:
        raise HTTPException(status_code=503, detail="Server not initialized")

    from benchmarks import run_comparison, run_engine_comparison

    use_router_engines = (
        full_url == FULL_PRECISION_URL
        and fp16_url == FP16_URL
        and quantized_url == QUANTIZED_URL
    )

    if use_router_engines:
        results = run_engine_comparison(
            {
                "full_precision": router_instance.full_precision,
                "fp16": router_instance.fp16,
                "quantized": router_instance.quantized,
            },
            n_requests=n_requests,
        )
    else:
        results = run_comparison(
            full_precision_url=full_url,
            fp16_url=fp16_url,
            quantized_url=quantized_url,
            n_requests=n_requests,
        )

    if all(result.error for result in results.values()):
        raise HTTPException(
            status_code=503,
            detail="Benchmark failed for all backends. Start backend servers or enable MOCK_MODE=true.",
        )

    from benchmarks.reporter import generate_report
    return generate_report(results)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=9000)
