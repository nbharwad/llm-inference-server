import math
import statistics
import time
from dataclasses import dataclass
from typing import Any

import requests

from engines.base import BaseEngine
from models import BenchmarkResult


PROMPTS = [
    "Explain RAG in simple terms.",
    "What is LangChain used for?",
    "Summarize transformer architecture.",
    "What is model quantization?",
    "Explain vector databases.",
]


def percentile(sorted_values: list[float], p: float) -> float:
    if not sorted_values:
        return 0.0
    index = max(0, math.ceil(p * len(sorted_values)) - 1)
    return sorted_values[index]


@dataclass
class BenchmarkConfig:
    base_url: str
    model_type: str
    n_requests: int = 20
    max_tokens: int = 100
    temperature: float = 0.7
    timeout: float = 60.0


def empty_benchmark_result(
    model_type: str,
    backend: str = "unavailable",
    error: str | None = None,
) -> BenchmarkResult:
    return BenchmarkResult(
        model_type=model_type,
        backend=backend,
        requests=0,
        avg_latency_ms=0.0,
        p50_latency_ms=0.0,
        p95_latency_ms=0.0,
        min_latency_ms=0.0,
        max_latency_ms=0.0,
        throughput_req_per_sec=0.0,
        avg_tokens_per_second=0.0,
        gpu_memory_used_gb=0.0,
        error=error,
    )


def _result_from_samples(
    *,
    model_type: str,
    backend: str,
    latencies_ms: list[float],
    tokens_generated: list[int],
    gpu_memory_samples: list[float],
) -> BenchmarkResult:
    if not latencies_ms:
        raise RuntimeError("No successful requests")

    sorted_latencies = sorted(latencies_ms)
    total_time_s = sum(latencies_ms) / 1000

    return BenchmarkResult(
        model_type=model_type,
        backend=backend,
        requests=len(latencies_ms),
        avg_latency_ms=statistics.fmean(latencies_ms),
        p50_latency_ms=percentile(sorted_latencies, 0.50),
        p95_latency_ms=percentile(sorted_latencies, 0.95),
        min_latency_ms=min(latencies_ms),
        max_latency_ms=max(latencies_ms),
        throughput_req_per_sec=len(latencies_ms) / total_time_s if total_time_s else 0,
        avg_tokens_per_second=sum(tokens_generated) / total_time_s if total_time_s else 0,
        gpu_memory_used_gb=statistics.fmean(gpu_memory_samples) if gpu_memory_samples else 0.0,
    )


def _health_backend_name(base_url: str, default: str) -> str:
    try:
        response = requests.get(f"{base_url}/health", timeout=5.0)
        response.raise_for_status()
        return response.json().get("backend", default)
    except Exception:
        return default


def run_benchmark(config: BenchmarkConfig) -> BenchmarkResult:
    """Run benchmark against a single backend."""
    latencies_ms: list[float] = []
    tokens_generated: list[int] = []
    gpu_memory_samples: list[float] = []
    
    for i in range(config.n_requests):
        prompt = PROMPTS[i % len(PROMPTS)]
        start_time = time.perf_counter()
        
        try:
            response = requests.post(
                f"{config.base_url}/generate",
                json={
                    "prompt": prompt,
                    "max_tokens": config.max_tokens,
                    "temperature": config.temperature,
                },
                timeout=config.timeout,
            )
            response.raise_for_status()
            data = response.json()
            
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            latencies_ms.append(elapsed_ms)
            
            text = data.get("response", "")
            tokens_generated.append(len(text.split()))
            gpu_memory = data.get("gpu_memory_used_gb")
            if isinstance(gpu_memory, (int, float)):
                gpu_memory_samples.append(float(gpu_memory))
            
        except Exception as e:
            print(f"Request {i} failed: {e}")
            continue

    return _result_from_samples(
        model_type=config.model_type,
        backend=_health_backend_name(config.base_url, default="unknown"),
        latencies_ms=latencies_ms,
        tokens_generated=tokens_generated,
        gpu_memory_samples=gpu_memory_samples,
    )


def run_engine_benchmark(
    *,
    engine: BaseEngine,
    model_type: str,
    n_requests: int = 20,
    max_tokens: int = 100,
    temperature: float = 0.7,
) -> BenchmarkResult:
    """Run benchmark against an in-process engine instance."""
    latencies_ms: list[float] = []
    tokens_generated: list[int] = []
    gpu_memory_samples: list[float] = []

    for i in range(n_requests):
        prompt = PROMPTS[i % len(PROMPTS)]

        try:
            result = engine.generate(
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            latencies_ms.append(result.latency_ms)
            tokens_generated.append(result.tokens_generated)
            if result.gpu_memory_gb is not None:
                gpu_memory_samples.append(result.gpu_memory_gb)
        except Exception as e:
            print(f"Request {i} failed: {e}")
            continue

    return _result_from_samples(
        model_type=model_type,
        backend=engine.backend,
        latencies_ms=latencies_ms,
        tokens_generated=tokens_generated,
        gpu_memory_samples=gpu_memory_samples,
    )


def run_comparison(
    full_precision_url: str = "http://127.0.0.1:8000",
    fp16_url: str = "http://127.0.0.1:8001",
    quantized_url: str = "http://127.0.0.1:8002",
    n_requests: int = 20,
) -> dict[str, BenchmarkResult]:
    """Run benchmarks against all three backends."""
    results = {}
    
    for name, url, model_type in [
        ("full_precision", full_precision_url, "full_precision"),
        ("fp16", fp16_url, "fp16"),
        ("quantized", quantized_url, "int8"),
    ]:
        try:
            results[name] = run_benchmark(BenchmarkConfig(
                base_url=url,
                model_type=model_type,
                n_requests=n_requests,
            ))
            print(f"Completed benchmark for {name}")
        except Exception as e:
            print(f"Benchmark for {name} failed: {e}")
            results[name] = empty_benchmark_result(
                model_type=model_type,
                error=str(e),
            )
    
    return results


def run_engine_comparison(
    engines: dict[str, BaseEngine],
    n_requests: int = 20,
) -> dict[str, BenchmarkResult]:
    """Run benchmarks against in-process engines."""
    results: dict[str, BenchmarkResult] = {}

    for name, model_type in [
        ("full_precision", "full_precision"),
        ("fp16", "fp16"),
        ("quantized", "int8"),
    ]:
        engine = engines.get(name)
        if engine is None:
            results[name] = empty_benchmark_result(
                model_type=model_type,
                error="Engine not configured",
            )
            continue

        try:
            results[name] = run_engine_benchmark(
                engine=engine,
                model_type=model_type,
                n_requests=n_requests,
            )
            print(f"Completed benchmark for {name}")
        except Exception as e:
            print(f"Benchmark for {name} failed: {e}")
            results[name] = empty_benchmark_result(
                model_type=model_type,
                backend=engine.backend,
                error=str(e),
            )

    return results
