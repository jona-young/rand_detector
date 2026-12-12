import os, random
from PIL import Image, ImageOps

def pad_to_square(img):
    img = ImageOps.exif_transpose(img)
    side = max(img.size)
    return ImageOps.pad(img, (side, side), color=(0, 0, 0))

val_dir = 'data/resoles/val'
out_dir = 'val_preview'
os.makedirs(out_dir, exist_ok=True)

for cls in ['normal', 'rand_repaired']:
    files = sorted(os.listdir(os.path.join(val_dir, cls)))
    for name in random.sample(files, 6):
        img = pad_to_square(Image.open(os.path.join(val_dir, cls, name)).convert('RGB'))
        # Same photo at both sizes, side by side: 224 shown at 448 so you can compare
        small = img.resize((224, 224)).resize((448, 448), Image.NEAREST)
        large = img.resize((448, 448))
        combo = Image.new('RGB', (896, 448))
        combo.paste(small, (0, 0))
        combo.paste(large, (448, 0))
        combo.save(os.path.join(out_dir, f'{cls}__{name}.png'))

print(f'Saved to {out_dir}/')