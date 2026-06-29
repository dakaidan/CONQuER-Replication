import torch
import torchvision.models as models
from torch_mlir.fx import export_and_import

print("Loading pre-trained EfficientNet-V2-S...")
model = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.IMAGENET1K_V1)
model.eval()

# EfficientNet typically uses 384x384 input resolution,
# but you can force 224x224 if you want to keep data consistent with ResNet.
input_shape = (1, 3, 224, 224)
dummy_input = torch.randn(input_shape)

print("Tracing model...")
tosa_mlir = export_and_import(
    model,
    dummy_input,
    output_type="tosa",
    experimental_support_mutation=True
)

with open("model_tosa.mlir", "w") as f:
    f.write(str(tosa_mlir))
print("Saved!")
