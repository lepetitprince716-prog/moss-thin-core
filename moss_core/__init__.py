"""BF16 MOSS-Image-Base training."""
import os

# Set before importing PyTorch or the optional attention extension.
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["FLASH_ATTN_FP16ACC"] = "0"
os.environ["FLASH_ATTN_FP16ACC_FWD"] = "0"
os.environ.pop("FLASH_ATTN_FP16ACC_DQ_SHIFT", None)

__version__ = "0.4.0"
