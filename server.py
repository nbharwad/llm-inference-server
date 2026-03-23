import os
import time
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_NAME = os.getenv("MODEL_NAME", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
LLM_BACKEND = os.getenv("LLM_BACKEND", "auto").lower()
VLLM_DTYPE = os.getenv("VLLM_DTYPE")
VLLM_QUANTIZATION = os.getenv("VLLM_QUANTIZATION")
DEFAULT_MAX_TOKENS = int(os.getenv("DEFAULT_MAX_TOKENS", "200"))
DEFAULT_TEMPERATURE = float(os.getenv("DEFAULT_TEMPERATURE", "0.7"))


class PromptRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    max_tokens: int = Field(default=DEFAULT_MAX_TOKENS, ge=1, le=2048)
    temperature: float = Field(default=DEFAULT_TEMPERATURE, ge=0.0, le=2.0)


class GenerateResponse(BaseModel):
    prompt: str
    response: str
    backend: str
    model: str
    latency_ms: float
    engine_details: dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: str
    backend: str
    model: str
    quantization: Optional[str] = None
    dtype: Optional[str] = None
    startup_warning: Optional[str] = None


class BaseEngine:
    backend = "base"

    def __init__(self, model_name: str, quantization: Optional[str] = None, dtype: Optional[str] = None):
        self.model_name = model_name
        self.quantization = quantization
        self.dtype = dtype

    def generate(self, prompt: str, max_tokens: int, temperature: float) -> tuple[str, dict[str, Any]]:
        raise NotImplementedError

    def health(self) -> HealthResponse:
        return HealthResponse(status="ok", backend=self.backend, model=self.model_name, quantization=self.quantization, dtype=self.dtype)


class MockEngine(BaseEngine):
    backend = "mock"

    def generate(self, prompt: str, max_tokens: int, temperature: float) -> tuple[str, dict[str, Any]]:
        lower_prompt = prompt.lower()
        if "rag" in lower_prompt:
            body = "RAG combines retrieval with generation. First the system fetches relevant documents, then the language model answers using that context."
        elif "langchain" in lower_prompt:
            body = "LangChain helps developers orchestrate LLM workflows such as prompt templates, tool calling, retrieval, and memory."
        elif "transformer" in lower_prompt:
            body = "Transformers use self-attention to weigh relationships between tokens, which makes them strong at understanding context."
        elif "quantization" in lower_prompt:
            body = "Model quantization reduces numeric precision, which lowers memory usage and can improve inference speed at the cost of some quality."
        elif "vector database" in lower_prompt:
            body = "Vector databases store embeddings and make semantic search fast through nearest-neighbor lookup."
        else:
            body = "This is a mock response. Switch to LLM_BACKEND=vllm on a compatible Linux environment to serve a real model with vLLM."

        response = f"{body}\n\nPrompt: {prompt}\nTemperature: {temperature}\nMax tokens: {max_tokens}"
        details = {"mode": "mock", "note": "Useful for local API development when vLLM is unavailable."}
        return response, details


class VLLMEngine(BaseEngine):
    backend = "vllm"

    def __init__(self, model_name: str, quantization: Optional[str] = None, dtype: Optional[str] = None):
        super().__init__(model_name=model_name, quantization=quantization, dtype=dtype)
        try:
            from vllm import LLM, SamplingParams
        except Exception as exc:
            raise RuntimeError("Could not import vLLM. Install on Linux/Python and set LLM_BACKEND=vllm.") from exc

        llm_kwargs: dict[str, Any] = {"model": model_name}
        if quantization:
            llm_kwargs["quantization"] = quantization
        if dtype:
            llm_kwargs["dtype"] = dtype

        self._sampling_params_cls = SamplingParams
        self._llm = LLM(**llm_kwargs)
        self._llm_kwargs = llm_kwargs

    def generate(self, prompt: str, max_tokens: int, temperature: float) -> tuple[str, dict[str, Any]]:
        sampling_params = self._sampling_params_cls(temperature=temperature, max_tokens=max_tokens)
        outputs = self._llm.generate([prompt], sampling_params)
        if not outputs or not outputs[0].outputs:
            raise RuntimeError("vLLM returned no completions.")

        best_output = outputs[0].outputs[0]
        details = {"mode": "vllm", "finish_reason": getattr(best_output, "finish_reason", None), "llm_kwargs": self._llm_kwargs}
        return best_output.text, details


def _create_engine() -> tuple[BaseEngine, Optional[str]]:
    if LLM_BACKEND not in {"auto", "mock", "vllm"}:
        raise RuntimeError(f"LLM_BACKEND must be one of: auto, mock, vllm. Received: {LLM_BACKEND!r}")

    if LLM_BACKEND == "mock":
        return MockEngine(model_name=MODEL_NAME, quantization=VLLM_QUANTIZATION, dtype=VLLM_DTYPE), None

    try:
        engine = VLLMEngine(model_name=MODEL_NAME, quantization=VLLM_QUANTIZATION, dtype=VLLM_DTYPE)
        return engine, None
    except Exception as exc:
        if LLM_BACKEND == "vllm":
            raise
        warning = f"Falling back to mock backend because vLLM could not be initialized: {exc}"
        print(f"WARNING: {warning}")
        return MockEngine(model_name=MODEL_NAME, quantization=VLLM_QUANTIZATION, dtype=VLLM_DTYPE), warning


app = FastAPI(title="vLLM Model Server", version="1.0.0")
app.state.engine = None
app.state.startup_warning = None


@app.on_event("startup")
async def startup():
    engine, startup_warning = _create_engine()
    app.state.engine = engine
    app.state.startup_warning = startup_warning


@app.get("/", tags=["meta"])
def root() -> dict[str, str]:
    engine = app.state.engine
    return {"message": "vLLM Model Server is running.", "backend": engine.backend, "model": engine.model_name}


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health() -> HealthResponse:
    result = app.state.engine.health()
    result.startup_warning = app.state.startup_warning
    return result


@app.post("/generate", response_model=GenerateResponse, tags=["inference"])
def generate(request: PromptRequest) -> GenerateResponse:
    engine = app.state.engine
    start_time = time.perf_counter()
    try:
        text, details = engine.generate(prompt=request.prompt, max_tokens=request.max_tokens, temperature=request.temperature)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    latency_ms = (time.perf_counter() - start_time) * 1000
    return GenerateResponse(
        prompt=request.prompt,
        response=text,
        backend=engine.backend,
        model=engine.model_name,
        latency_ms=round(latency_ms, 2),
        engine_details=details,
    )


if __name__ == "__main__":
    import uvicorn
    import sys
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    uvicorn.run(app, host="0.0.0.0", port=port)
