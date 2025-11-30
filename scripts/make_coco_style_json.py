import json
import os
import argparse
import csv
import sys

max_int = sys.maxsize
while True:
    try:
        csv.field_size_limit(max_int)
        break
    except OverflowError:
        max_int = int(max_int/10)

parser = argparse.ArgumentParser()
parser.add_argument('--image-dir', required=True, help='Path to folder containing actual .jpg/.png images')
parser.add_argument('--report-csv', required=True, help='Path to indiana_reports.csv')
parser.add_argument('--projection-csv', required=True, help='Path to indiana_projections.csv')
parser.add_argument('--out-json', required=True, help='Output path for annotations.json')
args = parser.parse_args()

# 1. Load Findings (Captions) from Reports CSV
# Map: uid -> findings_text
uid_to_captions = {}
print(f"Loading reports from {args.report_csv}...")

with open(args.report_csv, 'r', encoding='utf-8-sig') as f:
    reader = csv.DictReader(f)
    for row in reader:
        uid = row['uid']
        findings = row['findings']
        
        # Basic cleanup: Skip if findings are empty or 'None'
        if findings and findings.lower() != 'none':
            uid_to_captions[uid] = findings.strip()

print(f"Loaded captions for {len(uid_to_captions)} unique UIDs.")

# 2. Load Filenames from Projections CSV
# Filter: Only 'Frontal' -> Match with UID
image_entries = []

print(f"Loading projections from {args.projection_csv}...")

with open(args.projection_csv, 'r', encoding='utf-8-sig') as f:
    reader = csv.DictReader(f)
    for row in reader:
        # Constraint: Take only Frontal images
        if row['projection'].strip() == 'Frontal':
            uid = row['uid']
            filename = row['filename'].replace('.png', '.jpg')
            
            # Only add if we actually have a caption for this UID
            if uid in uid_to_captions:
                caption = uid_to_captions[uid]
                image_entries.append({
                    'filename': filename,
                    'caption': caption
                })

# 3. Build COCO-style JSON Structure
images = []
annotations = []

# Sort to ensure consistent ID assignment across runs
image_entries.sort(key=lambda x: x['filename'])

print(f"Processing {len(image_entries)} valid Frontal images...")

for i, entry in enumerate(image_entries, start=1):
    # Create Image Dictionary
    # Note: 'id' must be an integer. We use the loop index 'i'.
    img_dict = {
        'file_name': entry['filename'],
        'id': i
    }
    images.append(img_dict)

    # Create Annotation Dictionary
    # Note: 'image_id' links this caption to the image above
    ann_dict = {
        'image_id': i,
        'id': i,
        'caption': entry['caption']
    }
    annotations.append(ann_dict)

final_json = {
    'info': {'description': 'Indiana Chest X-Ray (Frontal Only)'},
    'images': images,
    'annotations': annotations
}

# 4. Save to File
with open(args.out_json, 'w', encoding='utf-8') as f:
    json.dump(final_json, f, indent=2, ensure_ascii=False)

print(f"Success! Saved {len(images)} images and annotations to {args.out_json}")