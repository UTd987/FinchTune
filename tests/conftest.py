import os

# No GPU? Run Triton kernels in its CPU interpreter so correctness tests still work.
# Must be set before triton is imported anywhere.
try:
    import torch  # noqa: E402
    _has_gpu = torch.cuda.is_available()
except ImportError:
    _has_gpu = False
if not _has_gpu:
    os.environ.setdefault("TRITON_INTERPRET", "1")
