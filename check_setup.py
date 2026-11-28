import sys
import torch
import rasterio
import numpy as np

print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("NumPy:", np.__version__)
print("Rasterio:", rasterio.__version__)

print("\n--- GPU Information ---")

if torch.cuda.is_available():
    print("CUDA available: Yes")
    print("CUDA version:", torch.version.cuda)
    print("GPU:", torch.cuda.get_device_name(0))

    vram = torch.cuda.get_device_properties(0).total_memory
    print(f"VRAM: {vram / 1024**3:.2f} GB")

    x = torch.rand(1000, 1000, device="cuda")
    print("GPU computation: Successful")
else:
    print("CUDA available: No")