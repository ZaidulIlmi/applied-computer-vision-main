import torch
import torchvision.models as models
import timm
import time

# 1. Load Model (Mata/Backbone saja)
resnet = models.resnet18(weights="DEFAULT")
effnet = timm.create_model('efficientnet_b0', pretrained=True)

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def measure_latency(model, input_size=(1, 3, 224, 224)):
    dummy_input = torch.randn(input_size)
    model.eval()
    start_time = time.time()
    with torch.no_grad():
        for _ in range(100): # Running 100 kali untuk rata-rata
            _ = model(dummy_input)
    end_time = time.time()
    return (end_time - start_time) / 100 * 1000 # dalam milidetik (ms)

# Eksekusi
print(f"ResNet-18 Parameters: {count_parameters(resnet):,}")
print(f"ResNet-18 Latency: {measure_latency(resnet):.2f} ms")
print("-" * 30)
print(f"EfficientNet-B0 Parameters: {count_parameters(effnet):,}")
print(f"EfficientNet-B0 Latency: {measure_latency(effnet):.2f} ms")