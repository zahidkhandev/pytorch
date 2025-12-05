import torch

print("Is CUDA available:", torch.cuda.is_available())
print("PyTorch CUDA version built with:", torch.version.cuda)
print("Number of GPUs detected:", torch.cuda.device_count())
