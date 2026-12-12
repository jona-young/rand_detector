# License: BSD
# Author: Sasank Chilamkurthy

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
import torch.backends.cudnn as cudnn
import numpy as np
import torchvision
from torchvision import datasets, models, transforms
import matplotlib.pyplot as plt
import time
import os
from PIL import Image, ImageOps
from tempfile import TemporaryDirectory
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


MODEL_PATH = 'model_ft.pt'
IMG_SIZE = 384          # try 224 vs 384 (or 448)
FREEZE_BACKBONE = False  # True = fixed feature extractor, False = fine-tune everything

# Sets a random seed on each run to ensure results are more trustworth
SEED = 2
torch.manual_seed(SEED)
np.random.seed(SEED)
import random; random.seed(SEED)

def pad_to_square(img):
    """Apply EXIF rotation, then pad the shorter side so the whole photo is kept.

    The shoes are not in a consistent spot in the frame, so we avoid cropping
    the original photo and instead letterbox it into a square.
    """
    img = ImageOps.exif_transpose(img)
    w, h = img.size
    side = max(w, h)
    return ImageOps.pad(img, (side, side), color=(0, 0, 0))


# Data augmentation and normalization for training
# Just normalization for validation
data_transforms = {
    'train': transforms.Compose([
        transforms.Lambda(pad_to_square),
        transforms.Resize(int(IMG_SIZE * 1.07)),
        transforms.RandomRotation(30),
        # Mild crop: keeps 80-100% of the image so the shoe stays in frame
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
    'val': transforms.Compose([
        transforms.Lambda(pad_to_square),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]),
}

data_dir = 'data/resoles_bypair'
image_datasets = {x: datasets.ImageFolder(os.path.join(data_dir, x),
                                          data_transforms[x])
                  for x in ['train', 'val']}
dataloaders = {x: torch.utils.data.DataLoader(image_datasets[x], batch_size=16,
                                             shuffle=True, num_workers=4)
              for x in ['train', 'val']}
dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
class_names = image_datasets['train'].classes

# We want to be able to train our model on an `accelerator <https://pytorch.org/docs/stable/torch.html#accelerators>`__
# such as CUDA, MPS, MTIA, or XPU. If the current accelerator is available, we will use it. Otherwise, we use the CPU.

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
# print(f"Using {device} device")

def imshow(inp, title=None):
    """Display image for Tensor."""
    inp = inp.numpy().transpose((1, 2, 0))
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    inp = std * inp + mean
    inp = np.clip(inp, 0, 1)
    plt.imshow(inp)

    if title is not None:
        plt.title(title)

    plt.pause(0.001)  # pause a bit so that plots are updated

# Get a batch of training data
# inputs, classes = next(iter(dataloaders['train']))

# # Make a grid from batch
# out = torchvision.utils.make_grid(inputs)

# imshow(out, title=[class_names[x] for x in classes])
# plt.show()  # keep the window open until closed

def train_model(model, criterion, optimizer, scheduler, num_epochs=25):
    since = time.time()
    # Create a temporary directory to save training checkpoints
    with TemporaryDirectory() as tempdir:
        best_model_params_path = os.path.join(tempdir, 'best_model_params.pt')

        torch.save(model.state_dict(), best_model_params_path)
        best_acc = 0.0

        for epoch in range(num_epochs):
            print(f'Epoch {epoch}/{num_epochs - 1}')
            print('-' * 10)

            # Each epoch has a training and validation phase
            for phase in ['train', 'val']:
                if phase == 'train':
                    model.train() # Set model to training mode
                    if FREEZE_BACKBONE:
                        for m in model.modules():
                            if isinstance(m, nn.BatchNorm2d):
                                m.eval()
                else:
                    model.eval() # Set model to evaluate mode


                running_loss = 0.0
                running_corrects = 0

                # Iterate over data
                for inputs, labels in dataloaders[phase]:
                    inputs = inputs.to(device)
                    labels = labels.to(device)

                    #zero the parameter gradients
                    optimizer.zero_grad()

                    # forward
                    # track history if only in train

                    with torch.set_grad_enabled(phase == 'train'):
                        outputs = model(inputs)
                        _, preds = torch.max(outputs, 1)
                        loss = criterion(outputs, labels)

                        # backward + optimize only if in training phase
                        if phase == 'train':
                            loss.backward()
                            optimizer.step()


                    # statistics
                    running_loss += loss.item() * inputs.size(0)
                    running_corrects += torch.sum(preds == labels.data) # if predicted values are what is labelled, increase running correct values

                if phase == 'train':
                    scheduler.step()

                epoch_loss = running_loss / dataset_sizes[phase]
                epoch_acc = running_corrects.double() / dataset_sizes[phase]

                print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

                # deep copy the model
                if phase == 'val' and epoch_acc > best_acc:
                    best_acc = epoch_acc
                    torch.save(model.state_dict(), best_model_params_path)
            
            print()

        time_elapsed = time.time() - since
        print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
        print(f'Best val Acc: {best_acc:4f}')

        # load best model weights
        model.load_state_dict(torch.load(best_model_params_path, weights_only=True))

    return model

def visualize_model(model, num_images=6):
    was_training = model.training
    model.eval()
    images_so_far = 0
    fig = plt.figure()

    with torch.no_grad():
        for i, (inputs, labels) in enumerate(dataloaders['val']):
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)

            for j in range(inputs.size()[0]):
                images_so_far += 1
                ax = plt.subplot(num_images//2, 2, images_so_far)
                ax.axis('off')
                ax.set_title(f'predicted: {class_names[preds[j]]}')
                imshow(inputs.cpu().data[j])

                if images_so_far == num_images:
                    model.train(mode=was_training)
                    return

        model.train(mode=was_training)

def visualize_gradcam(model, num_images=6):
    model.eval()

    last_stage = model.features[-1]
    for p in last_stage.parameters():
        p.requires_grad_(True)

    target_layers = [last_stage[-1]]
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    # Scan the whole val set for misclassified images
    wrong_inputs, wrong_labels, wrong_preds = [], [], []
    with torch.no_grad():
        for inputs, labels in dataloaders['val']:
            inputs = inputs.to(device)
            preds = model(inputs).argmax(1).cpu()
            mask = preds != labels
            wrong_inputs.append(inputs[mask.to(device)])
            wrong_labels.append(labels[mask])
            wrong_preds.append(preds[mask])

    inputs = torch.cat(wrong_inputs)[:num_images]
    labels = torch.cat(wrong_labels)[:num_images]
    preds = torch.cat(wrong_preds)[:num_images]

    print(f'{len(torch.cat(wrong_labels))} misclassified val images, showing {len(labels)}')

    with GradCAM(model=model, target_layers=target_layers) as cam:
        grayscale_cams = cam(input_tensor=inputs, targets=[ClassifierOutputTarget(int(l)) for l in labels])
        # grayscale_cams = cam(input_tensor=inputs, targets=[ClassifierOutputTarget(int(p)) for p in preds])

    rows = (num_images + 1) // 2
    plt.figure(figsize=(8, 4 * rows))
    for j in range(inputs.size(0)):
        rgb = inputs[j].cpu().numpy().transpose(1, 2, 0)
        rgb = np.clip(std * rgb + mean, 0, 1).astype(np.float32)
        overlay = show_cam_on_image(rgb, grayscale_cams[j], use_rgb=True)

        ax = plt.subplot(rows, 2, j+1)
        ax.imshow(overlay)
        ax.axis('off')
        ax.set_title(f'pred: {class_names[preds[j]]} | true: {class_names[labels[j]]}')

    plt.tight_layout()
    plt.show()


model_ft = models.convnext_tiny(weights="IMAGENET1K_V1")
if FREEZE_BACKBONE:
    for param in model_ft.parameters():
        param.requires_grad = False

num_ftrs = model_ft.classifier[2].in_features

# Here the size of each output sample is set to 2.
# Alternatively it can be generalized to ``nn.Linear(num_ftrs, len(class_names))``.

model_ft.classifier[2] = nn.Linear(num_ftrs, 2)
model_ft = model_ft.to(device)
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

# Observe that all parameters are being optimized
# Only pass the parameters that are actually trainable
# 1e-4, 1e-5
optimizer_ft = optim.AdamW([p for p in model_ft.parameters() if p.requires_grad],
                         lr=1e-4)

warmup = lr_scheduler.LinearLR(optimizer_ft, start_factor=0.1, total_iters=2)
cosine = lr_scheduler.CosineAnnealingLR(optimizer_ft, T_max=25 - 2)
exp_lr_scheduler = lr_scheduler.SequentialLR(optimizer_ft, [warmup, cosine], milestones=[2])



if os.path.exists(MODEL_PATH):
    print(f'Loading saved weights from {MODEL_PATH}')
    model_ft.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
else:
    model_ft = train_model(model_ft, criterion, optimizer_ft, exp_lr_scheduler, num_epochs=25)
    torch.save(model_ft.state_dict(), MODEL_PATH)
    print(f'Saved weights to {MODEL_PATH}')

visualize_model(model_ft)
visualize_gradcam(model_ft)