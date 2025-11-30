# scripts/convert_gray_to_rgb.py
import os
from PIL import Image
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--in-dir', required=True)
parser.add_argument('--out-dir', required=True)
args = parser.parse_args()

os.makedirs(args.out_dir, exist_ok=True)

for fname in os.listdir(args.in_dir):
    if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff')):
        p = os.path.join(args.in_dir, fname)
        img = Image.open(p).convert('L')  # grayscale
        rgb = Image.merge('RGB', (img, img, img))
        out_p = os.path.join(args.out_dir, os.path.splitext(fname)[0] + '.jpg')
        rgb.save(out_p, quality=95)
print('done')