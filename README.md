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

The trained weights aren't included in this repository.
