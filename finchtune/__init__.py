"""finchtune: fast LLM fine-tuning you can read in a weekend."""
__version__ = "0.1.0.dev0"

from .model import FinchModel
from .patcher import patch_model

__all__ = ["FinchModel", "patch_model"]
