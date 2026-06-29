import torch
import torchvision.models as models
from torch_mlir.fx import export_and_import

print("Loading pre-trained MobileNetV2...")
model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)

model.eval()

# MobileNetV2 expects 224x224 RGB images
input_shape = (1, 3, 224, 224)
dummy_input = torch.randn(input_shape)

print("Tracing model to verify shape...")
with torch.no_grad():
    output_ones = model(torch.ones(input_shape))

print(f"Model output shape expected: {output_ones.shape}")

print("Converting to TOSA MLIR via FX...")

tosa_mlir = export_and_import(
    model,
    dummy_input,
    output_type="tosa",
    experimental_support_mutation=True
)

output_filename = "model_tosa.mlir"
with open(output_filename, "w") as f:
    top5_idx = torch.topk(output_ones, k=5).indices[0].tolist()
    top5_values = output_ones[0, top5_idx].tolist()
    top5_str = ", ".join([f"{idx}:{value:.4f}" for idx, value in zip(top5_idx, top5_values)])
    f.write(f"// Model output on input of ones (top 5): {top5_str}\n")
    f.write(str(tosa_mlir))

print(f"Success! Frozen MLIR saved to '{output_filename}'.")