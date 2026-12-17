"""Evaluate model_ft.pt, rand_fp32.onnx and rand_int8.onnx on the validation set.

Reports accuracy, rand_repaired precision/recall, agreement with the PyTorch
model, file size and single-image CPU latency.

Usage:
    python eval_onnx.py
    python eval_onnx.py --threads 1 2 4   # CPU thread counts to time
"""
import argparse
import os
import time

import numpy as np
import onnxruntime as ort
import torch
from torchvision import datasets

from export_onnx import DATA_DIR, FP32_PATH, INT8_PATH, MODEL_PATH, load_model, preprocess


def load_val():
    ds = datasets.ImageFolder(os.path.join(DATA_DIR, 'val'), preprocess)
    xs, ys = zip(*(ds[i] for i in range(len(ds))))
    return torch.stack(xs).numpy(), np.array(ys), ds.classes


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def session(path, threads):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(path, opts, providers=['CPUExecutionProvider'])


def predict(fn, X, bs=16):
    return np.concatenate([fn(X[i:i + bs]) for i in range(0, len(X), bs)])


def latency_ms(fn, x, warmup=3, runs=20):
    for _ in range(warmup):
        fn(x)
    t = []
    for _ in range(runs):
        s = time.perf_counter()
        fn(x)
        t.append(time.perf_counter() - s)
    return 1000 * np.median(t)


def metrics(probs, y, ref_probs):
    pred = probs.argmax(1)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return {
        'correct': int((pred == y).sum()),
        'acc': (pred == y).mean(),
        'fp': fp,  # said "rand repaired" when it wasn't: the caption error
        'fn': fn,
        'prec': tp / max(tp + fp, 1),
        'rec': tp / max(tp + fn, 1),
        'agree': (pred == ref_probs.argmax(1)).mean(),
        'max_dp': np.abs(probs[:, 1] - ref_probs[:, 1]).max(),
    }


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--threads', type=int, nargs='+', default=[1, 4])
    args = ap.parse_args()

    X, y, classes = load_val()
    assert classes == ['normal', 'rand_repaired'], classes
    print(f'Validation: {len(y)} photos ({(y == 0).sum()} normal, {(y == 1).sum()} rand_repaired)\n')
    x1 = X[:1]

    torch_model = load_model()
    torch.set_num_threads(max(args.threads))

    def torch_fn(b):
        with torch.no_grad():
            return torch_model(torch.from_numpy(b)).numpy()

    ref = softmax(predict(torch_fn, X))

    rows = [('PyTorch (model_ft.pt)', MODEL_PATH, ref, {})]
    for torch_threads in args.threads:
        torch.set_num_threads(torch_threads)
        rows[0][3][torch_threads] = latency_ms(torch_fn, x1)

    for name, path in [('ONNX fp32', FP32_PATH), ('ONNX int8', INT8_PATH)]:
        sess = session(path, max(args.threads))
        probs = softmax(predict(lambda b: sess.run(None, {'input': b})[0], X))
        lat = {}
        for t in args.threads:
            s = session(path, t)
            lat[t] = latency_ms(lambda b: s.run(None, {'input': b})[0], x1)
        rows.append((name, path, probs, lat))

    lat_cols = ''.join(f'{f"ms @{t}thr":>10}' for t in args.threads)
    print(f'{"model":<22}{"MB":>7}{"correct":>9}{"acc":>7}{"FP":>4}{"FN":>4}'
          f'{"prec":>7}{"rec":>7}{"agree":>7}{"max|dp|":>9}{lat_cols}')
    for name, path, probs, lat in rows:
        m = metrics(probs, y, ref)
        lat_str = ''.join(f'{lat[t]:>10.0f}' for t in args.threads)
        print(f'{name:<22}{os.path.getsize(path) / 1e6:>7.1f}{m["correct"]:>5}/{len(y):<3}{m["acc"]:>7.3f}'
              f'{m["fp"]:>4}{m["fn"]:>4}{m["prec"]:>7.3f}{m["rec"]:>7.3f}{m["agree"]:>7.3f}'
              f'{m["max_dp"]:>9.4f}{lat_str}')

    print('\nFP = normal shoe called rand_repaired (wrong caption claim); FN = missed rand repair.')
    print('agree / max|dp| = prediction agreement and largest P(rand_repaired) gap vs PyTorch.')
    print('Latency = median single-image CPU inference, preprocessing excluded.')
