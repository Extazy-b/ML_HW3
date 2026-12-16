import sys

import numpy
import sklearn
import torch
import torchvision

print("=" * 50)
print("PYTHON ENVIRONMENT")
print("=" * 50)

print(f"Python:       {sys.version}")
print(f"PyTorch:      {torch.__version__}")
print(f"TorchVision:  {torchvision.__version__}")
print(f"NumPy:        {numpy.__version__}")
print(f"Scikit-learn: {sklearn.__version__}")

print("\n" + "=" * 50)
print("DEVICE")
print("=" * 50)

print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

print("\n" + "=" * 50)
print("TENSOR TEST")
print("=" * 50)

x = torch.randn(3, 224, 224)
print(f"Tensor shape: {x.shape}")
print(f"Tensor device: {x.device}")

print("\nEnvironment OK!")
