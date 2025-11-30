import json
import random
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--input-json', required=True, help='Input huge annotation file')
parser.add_argument('--out-train', required=True, help='Output train file')
parser.add_argument('--out-val', required=True, help='Output val file')
parser.add_argument('--ratio', type=float, default=0.8, help='Train ratio (e.g., 0.8)')
args = parser.parse_args()

# Load the full data
with open(args.input_json, 'r', encoding='utf-8') as f:
    data = json.load(f)

images = data['images']
annotations = data['annotations']
info = data.get('info', {})

# Group annotations by image_id so we don't split a single image's captions across sets
# (Though in your case, 1 image = 1 caption, this is safer)
img_to_anns = {}
for ann in annotations:
    img_id = ann['image_id']
    if img_id not in img_to_anns:
        img_to_anns[img_id] = []
    img_to_anns[img_id].append(ann)

# Shuffle images
random.seed(42) # Fixed seed for reproducibility
random.shuffle(images)

# Split index
split_idx = int(len(images) * args.ratio)
train_images = images[:split_idx]
val_images = images[split_idx:]

# Build Train Set
train_anns = []
for img in train_images:
    if img['id'] in img_to_anns:
        train_anns.extend(img_to_anns[img['id']])

# Build Val Set
val_anns = []
for img in val_images:
    if img['id'] in img_to_anns:
        val_anns.extend(img_to_anns[img['id']])

# Save Files
train_data = {'info': info, 'images': train_images, 'annotations': train_anns}
val_data = {'info': info, 'images': val_images, 'annotations': val_anns}

with open(args.out_train, 'w', encoding='utf-8') as f:
    json.dump(train_data, f, indent=2)
print(f"Saved Train: {len(train_images)} images to {args.out_train}")

with open(args.out_val, 'w', encoding='utf-8') as f:
    json.dump(val_data, f, indent=2)
print(f"Saved Val: {len(val_images)} images to {args.out_val}")