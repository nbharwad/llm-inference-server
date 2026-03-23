from typing import Any, Optional

try:
    import pynvml
    PYNVML_AVAILABLE = True
except ImportError:
    PYNVML_AVAILABLE = False


class GPUMemoryTracker:
    """Track GPU memory usage using pynvml."""
    
    def __init__(self, device_id: int = 0):
        self.device_id = device_id
        self._handle = None
        if PYNVML_AVAILABLE:
            try:
                pynvml.nvmlInit()
                self._handle = pynvml.nvmlDeviceGetHandleByIndex(device_id)
            except Exception:
                self._handle = None
    
    def get_metrics(self) -> dict[str, Any]:
        """Get current GPU memory metrics."""
        if not self._handle:
            return self._get_fallback_metrics()
        
        try:
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
            utilization = pynvml.nvmlDeviceGetUtilizationRates(self._handle)
            
            return {
                "gpu_name": self._get_gpu_name(),
                "memory_used_gb": mem_info.used / (1024**3),
                "memory_total_gb": mem_info.total / (1024**3),
                "utilization_percent": utilization.gpu,
                "available": True,
            }
        except Exception:
            return self._get_fallback_metrics()
    
    def _get_gpu_name(self) -> str:
        """Get GPU name."""
        try:
            name = pynvml.nvmlDeviceGetName(self._handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8")
            return name
        except Exception:
            return "Unknown GPU"
    
    def _get_fallback_metrics(self) -> dict[str, Any]:
        """Fallback metrics when pynvml unavailable."""
        return {
            "gpu_name": "N/A",
            "memory_used_gb": 0.0,
            "memory_total_gb": 0.0,
            "utilization_percent": 0.0,
            "available": False,
        }
    
    def __del__(self):
        """Cleanup pynvml."""
        if PYNVML_AVAILABLE:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
