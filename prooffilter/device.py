"""Device selection: CUDA, then MPS, then CPU.

Set PYTORCH_ENABLE_MPS_FALLBACK=1 in the environment on Apple Silicon.
"""
import torch


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
