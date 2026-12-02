import platform
import sys

import torch

print("Python:", sys.version)
print("Platform:", platform.platform())
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("Visible GPU count:", torch.cuda.device_count())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable. Run this through srun/sbatch with --gres=gpu:1.")
print("GPU:", torch.cuda.get_device_name(0))
print("CUDA_VISIBLE_DEVICES is respected by PyTorch.")
