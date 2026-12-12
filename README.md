# rand_detector

An image classifier that tells whether a shoe has had a **rand repair**. The rand is the rubber strip that wraps around the toe and sides, where the upper meets the sole.

It was built for a shoe repair business that writes its social media captions automatically. Without a reliable signal, captions sometimes claimed a rand repair on shoes that hadn't had one. This model supplies that signal.

## Results

On a held-out validation set of 155 photos, the model gets **146–148 correct (about 94–95% accuracy)**. The exact number varies with the random seed.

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

## License

[MIT](LICENSE). This covers the code and the trained weights. `main.py` is adapted from the [PyTorch transfer learning tutorial](https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html) by Sasank Chilamkurthy (BSD license).
