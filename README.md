# rand_detector

An image classifier that tells whether a shoe has had a **rand repair**. The rand is the rubber strip that wraps around the toe and sides, where the upper meets the sole.

It was built for a shoe repair business that writes its social media captions automatically. Without a reliable signal, captions sometimes claimed a rand repair on shoes that hadn't had one. This model supplies that signal.

## Results

On a held-out validation set of 153 photos (57 normal, 96 rand repaired), the model gets **146–148 correct (about 95–97% accuracy)**. The exact number varies with the random seed. The released weights get 147 correct: they never label a normal shoe as rand repaired, and they miss 6 rand repairs.

Photos were split into train and validation **by shoe pair**: every photo of a given pair is in the same split. Close-up photos of the same shoe look very alike, so without this the validation score would be inflated.

## Model

- **Backbone:** ConvNeXt-Tiny pretrained on ImageNet. The whole network is fine-tuned, and the final layer is replaced with a two-class head (`normal`, `rand_repaired`).
- **Input:** 384×384. Photos are padded to a square rather than cropped, because the shoe isn't always centred in the frame.
- **Training:** AdamW (learning rate 1e-4), a 2-epoch linear warm-up followed by cosine decay, 25 epochs, batch size 16, and cross-entropy loss with 0.1 label smoothing.
- **Augmentation:** random rotation up to 30°, a mild random crop (80–100% of the image) and horizontal flips.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

A GPU is used if one is available; otherwise the model runs on the CPU.

## Data

The photos aren't included in this repository. `main.py` expects this layout, which works with torchvision's `ImageFolder`:

```
data/resoles_bypair/
├── train/
│   ├── normal/
│   └── rand_repaired/
└── val/
    ├── normal/
    └── rand_repaired/
```

The folder names become the class labels.

## Usage

```bash
python main.py
```

- If `model_ft.pt` doesn't exist, `main.py` trains a model, keeps the epoch with the best validation accuracy and saves it as `model_ft.pt`.
- If `model_ft.pt` exists, it loads that file instead of training.

In both cases it then shows sample validation predictions, followed by [Grad-CAM](https://arxiv.org/abs/1610.02391) heatmaps of the misclassified validation photos. The heatmaps show which part of each image the model relied on.

## Weights

Trained weights are attached to the [v1.0 release](https://github.com/jona-young/rand_detector/releases/tag/v1.0) (`model_ft.pt`, 107 MB). Download the file into the repository root and `main.py` will load it instead of training:

```bash
gh release download v1.0 --repo jona-young/rand_detector --pattern model_ft.pt
```

To use the weights in your own code:

```python
import torch
import torch.nn as nn
from torchvision import models

model = models.convnext_tiny()
model.classifier[2] = nn.Linear(model.classifier[2].in_features, 2)
model.load_state_dict(torch.load("model_ft.pt", map_location="cpu", weights_only=True))
model.eval()
# Output index 0 = normal, 1 = rand_repaired
```

Prepare images the same way as the validation set in `main.py`: pad to a square, resize to 384×384, then apply ImageNet normalization.

## ONNX

The [v1.1 release](https://github.com/jona-young/rand_detector/releases/tag/v1.1) adds `rand_fp32.onnx` (112 MB), an ONNX export of the same weights. Use it to run the model without PyTorch, for example with ONNX Runtime in a web app. On the validation set it gives the same prediction as the PyTorch model for every photo.

```bash
gh release download v1.1 --repo jona-young/rand_detector --pattern rand_fp32.onnx
```

- **Input** `input`: float32, shape `[batch, 3, 384, 384]`, RGB.
- **Output** `logits`: shape `[batch, 2]`. Index 0 = `normal`, 1 = `rand_repaired`.

Preprocess each photo exactly as `main.py` does for validation, or accuracy will drop:

1. Rotate it according to its EXIF orientation.
2. Pad it to a square with black. Don't crop it.
3. Resize to 384×384.
4. Scale pixels to 0–1, then normalize with mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`.

```python
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

session = ort.InferenceSession("rand_fp32.onnx")

img = ImageOps.exif_transpose(Image.open("shoe.jpg")).convert("RGB")
side = max(img.size)
img = ImageOps.pad(img, (side, side), color=(0, 0, 0)).resize((384, 384), Image.BILINEAR)
x = (np.asarray(img, dtype=np.float32) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
x = x.transpose(2, 0, 1)[None].astype(np.float32)

logits = session.run(None, {"input": x})[0]
print(["normal", "rand_repaired"][logits.argmax()])
```

To rebuild the ONNX files and compare them with the PyTorch model:

```bash
python export_onnx.py   # writes rand_fp32.onnx and rand_int8.onnx from model_ft.pt
python eval_onnx.py     # validation accuracy, agreement with PyTorch, file size, CPU latency
```

`export_onnx.py` also writes `rand_int8.onnx` (28 MB), a quantized version. It isn't released: it labels one normal shoe as rand repaired and changes some confidence scores by up to 0.37, and it's barely faster on CPU.

## License

[MIT](LICENSE). This covers the code and the trained weights. `main.py` is adapted from the [PyTorch transfer learning tutorial](https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html) by Sasank Chilamkurthy (BSD license).
