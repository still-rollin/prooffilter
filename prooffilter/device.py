"""Central device selection for ProofFilter.

Single place that decides where tensors live. Every script should do::

    from prooffilter.device import get_device
    device = get_device()

instead of copy-pasting the ``torch.device(...)`` one-liner (which had
drifted into ~10 files). Preference order: CUDA > MPS (Apple Silicon) > CPU.

Note: MPS fallback for unsupported ops is enabled by the *caller* via
``PYTORCH_ENABLE_MPS_FALLBACK=1``, not here -- importing this module must
never mutate global torch state as a side effect.
"""
import torch


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
