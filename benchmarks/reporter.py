from typing import Any

from models import BenchmarkResult, BenchmarkComparison


def _empty_result(model_type: str, error: str) -> BenchmarkResult:
    return BenchmarkResult(
        model_type=model_type,
        backend="unavailable",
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


def generate_report(results: dict[str, BenchmarkResult]) -> BenchmarkComparison:
    """Generate comparison report from benchmark results."""
    if not results:
        raise ValueError("No benchmark results provided")

    full_precision = results.get(
        "full_precision",
        _empty_result("full_precision", "Benchmark result missing"),
    )
    fp16 = results.get(
        "fp16",
        _empty_result("fp16", "Benchmark result missing"),
    )
    quantized = results.get(
        "quantized",
        _empty_result("int8", "Benchmark result missing"),
    )

    summary: dict[str, Any] = {}
    errors = {
        name: result.error
        for name, result in [
            ("full_precision", full_precision),
            ("fp16", fp16),
            ("quantized", quantized),
        ]
        if result.error
    }
    if errors:
        summary["errors"] = errors

    baseline = full_precision if not full_precision.error else None
    if baseline is None:
        for candidate in (fp16, quantized):
            if not candidate.error:
                baseline = candidate
                break

    if baseline is not None:
        baseline_name = baseline.model_type
        comparisons: dict[str, Any] = {}
        for name, result in [
            ("full_precision", full_precision),
            ("fp16", fp16),
            ("quantized", quantized),
        ]:
            if result.error or result is baseline:
                continue

            speedup = baseline.avg_latency_ms / result.avg_latency_ms if result.avg_latency_ms > 0 else 0
            mem_reduction = (
                (baseline.gpu_memory_used_gb - result.gpu_memory_used_gb) / baseline.gpu_memory_used_gb * 100
                if baseline.gpu_memory_used_gb > 0
                else 0
            )
            comparisons[name] = {
                "latency_speedup": round(speedup, 2),
                "memory_reduction_percent": round(mem_reduction, 1),
                "baseline": baseline_name,
            }

        if comparisons:
            summary["comparisons"] = comparisons

    return BenchmarkComparison(
        full_precision=full_precision,
        fp16=fp16,
        quantized=quantized,
        summary=summary,
    )


def print_report(comparison: BenchmarkComparison) -> None:
    """Print human-readable benchmark report."""
    print("\n" + "="*70)
    print("BENCHMARK COMPARISON REPORT")
    print("="*70)
    
    for name, result in [
        ("Full Precision (FP16)", comparison.full_precision),
        ("FP16 Mixed Precision", comparison.fp16),
        ("INT8 Quantized", comparison.quantized),
    ]:
        print(f"\n{name}:")
        if result.error:
            print(f"  Error:          {result.error}")
        print(f"  Requests:       {result.requests}")
        print(f"  Avg Latency:    {result.avg_latency_ms:.2f} ms")
        print(f"  P50 Latency:    {result.p50_latency_ms:.2f} ms")
        print(f"  P95 Latency:    {result.p95_latency_ms:.2f} ms")
        print(f"  Throughput:     {result.throughput_req_per_sec:.2f} req/s")
        print(f"  Tokens/sec:     {result.avg_tokens_per_second:.2f}")
    
    if comparison.summary:
        print("\n" + "-"*70)
        print("SUMMARY:")
        for name, metrics in comparison.summary.items():
            print(f"  {name}: {metrics}")
    
    print("\n" + "="*70)
