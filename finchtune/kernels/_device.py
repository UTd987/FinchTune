import os


def triton_ok(t) -> bool:
    """Can Triton kernels run on this tensor? GPU tensors, or any tensor in interpreter mode."""
    return t.is_cuda or os.environ.get("TRITON_INTERPRET") == "1"
