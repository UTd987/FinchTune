"""Hardware checks."""
import torch


def supports_bf16() -> bool:
    """True only where bf16 is native (NVIDIA compute capability >= 8.0: Ampere, Ada, Hopper, ...).

    `torch.cuda.is_bf16_supported()` also returns True on older GPUs such as the T4 (7.5),
    where bf16 is emulated: slower, and some kernels (e.g. bf16 GEMM with fp32 output,
    used by TRL's chunked log-probs) refuse to run. There, fp16 is the right choice.
    """
    if not torch.cuda.is_available():
        return False
    if torch.version.hip:                                   # ROCm: trust torch
        return torch.cuda.is_bf16_supported()
    return torch.cuda.get_device_capability()[0] >= 8


def default_dtype():
    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if supports_bf16() else torch.float16
