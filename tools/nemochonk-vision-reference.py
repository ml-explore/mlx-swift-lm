"""Regenerate the Pixtral vectors for NemoChonkVisionTests with MLX 0.32.5
and mlx-vlm at 9f940f1206be45051044b75d2b27f6a42832ae7d.
"""

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten
from mlx_vlm.models.pixtral.config import VisionConfig
from mlx_vlm.models.pixtral.vision import PixtralVisionModel

# Use IEEE float32 regardless of the GPU generation.
mx.set_default_device(mx.cpu)
config = VisionConfig(
    hidden_size=8, num_attention_heads=2, head_dim=4, num_hidden_layers=1,
    intermediate_size=16, patch_size=14, image_size=112,
)
model = PixtralVisionModel(config)
weights = []
for i, (name, param) in enumerate(sorted(tree_flatten(model.parameters()))):
    w = mx.random.uniform(-0.125, 0.125, param.shape, key=mx.random.key(i))
    weights.append((name, w + 1 if param.ndim == 1 else w))
model.update(tree_unflatten(weights))

for height, width in [(28, 56), (56, 28)]:
    pixels = mx.random.uniform(-1, 1, (1, height, width, 3), key=mx.random.key(42))
    features, _ = model(pixels)
    print(f"// {height} x {width}")
    for patch in features[0].tolist():
        print(", ".join(f"{value:.8g}" for value in patch) + ",")
