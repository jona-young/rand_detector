"""Export model_ft.pt to ONNX: rand_fp32.onnx and rand_int8.onnx.

The int8 model uses static quantization (QDQ format, per-channel weights),
calibrated on training photos so the validation set stays untouched.

Usage:
    python export_onnx.py                 # both files
    python export_onnx.py --calib 200     # more calibration photos
"""
import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import datasets, models, transforms

MODEL_PATH = 'model_ft.pt'
FP32_PATH = 'rand_fp32.onnx'
INT8_PATH = 'rand_int8.onnx'
DATA_DIR = 'data/resoles_bypair'
IMG_SIZE = 384
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def pad_to_square(img):
    img = ImageOps.exif_transpose(img)
    side = max(img.size)
    return ImageOps.pad(img, (side, side), color=(0, 0, 0))


# Same as the 'val' transform in main.py. Any app serving the ONNX model must
# reproduce this exactly.
preprocess = transforms.Compose([
    transforms.Lambda(pad_to_square),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def load_model():
    model = models.convnext_tiny()
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, 2)
    model.load_state_dict(torch.load(MODEL_PATH, map_location='cpu', weights_only=True))
    return model.eval()


def export_fp32(model):
    dummy = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)  # batch 2: a batch-1 example would pin the dim to 1
    batch = torch.export.Dim('batch', max=64)
    onnx_program = torch.onnx.export(
        model, (dummy,),
        input_names=['input'], output_names=['logits'],
        dynamic_shapes={'x': {0: batch}},
        dynamo=True,
    )
    onnx_program.optimize()
    onnx_program.save(FP32_PATH)

    # Fold any external-data file back into one self-contained .onnx
    import onnx
    m = onnx.load(FP32_PATH)
    onnx.save(m, FP32_PATH, save_as_external_data=False)
    if os.path.exists(FP32_PATH + '.data'):
        os.remove(FP32_PATH + '.data')
    onnx.checker.check_model(FP32_PATH)
    print(f'Wrote {FP32_PATH} ({os.path.getsize(FP32_PATH) / 1e6:.1f} MB)')


class CalibReader:
    """Feeds preprocessed training photos to the int8 calibrator."""

    def __init__(self, n, seed=0):
        ds = datasets.ImageFolder(os.path.join(DATA_DIR, 'train'), preprocess)
        idx = list(range(len(ds)))
        random.Random(seed).shuffle(idx)
        self.ds, self.idx = ds, iter(idx[:n])

    def get_next(self):
        i = next(self.idx, None)
        if i is None:
            return None
        x, _ = self.ds[i]
        return {'input': x.unsqueeze(0).numpy()}


def export_int8(n_calib):
    from onnxruntime.quantization import (CalibrationMethod, QuantFormat, QuantType,
                                          quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    prep_path = 'rand_fp32_prep.onnx'
    quant_pre_process(FP32_PATH, prep_path)
    try:
        quantize_static(
            prep_path, INT8_PATH, CalibReader(n_calib),
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            calibrate_method=CalibrationMethod.MinMax,
        )
    finally:
        os.remove(prep_path)
    print(f'Wrote {INT8_PATH} ({os.path.getsize(INT8_PATH) / 1e6:.1f} MB), '
          f'calibrated on {n_calib} training photos')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--calib', type=int, default=128, help='training photos used for int8 calibration')
    args = ap.parse_args()

    export_fp32(load_model())
    export_int8(args.calib)
