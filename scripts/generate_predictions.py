import os
# FIX: Prevent TF Crash and allow legacy code
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import sys
import json
import numpy as np
import tensorflow as tf
tf.compat.v1.disable_eager_execution()

# FIX: Add project root to path so we can import 'src'
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

from src import caption_generator

def main():
    # 1. Setup Paths
    # Point to where your model checkpoints are saved
    checkpoint_path = 'training_job' 
    # Point to your validation images
    val_image_dir = 'data/images_rgb' 
    # Point to your validation JSON
    val_json_path = 'data/captions_val.json'
    # Output file
    output_dir = 'results'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    output_path = os.path.join(output_dir, 'predictions_val.json')

    print("Loading model...")
    cg = caption_generator.CaptionGenerator(path_to_pretrained_model=checkpoint_path)

    print(f"Loading validation data from {val_json_path}...")
    with open(val_json_path, 'r', encoding='utf-8') as f:
        val_data = json.load(f)

    # Map filenames to IDs
    id_map = {img['file_name']: img['id'] for img in val_data['images']}
    
    results = []
    count = 0
    total = len(id_map)

    print(f"Generating captions for {total} images...")

    for fname, img_id in id_map.items():
        full_image_path = os.path.join(val_image_dir, fname)
        
        if not os.path.exists(full_image_path):
            print(f"Warning: Image not found {full_image_path}")
            continue

        try:
            # Generate caption
            # Note: The return values depend on your specific caption_generator implementation
            # Usually returns: (res, alpha, weights, img, activation_map)
            outputs = cg.get_outputs(full_image_path)
            
            # The first return value usually contains indices
            caption_indices = outputs[0]['caption_indices']
            
            # Convert indices to words
            indeces = [int(i) for i in caption_indices]
            
            # Remove '0' (pad) and join words
            sent = ' '.join([cg.dict_index_to_top_words.get(i, '') for i in indeces if i != 0])
            
            # Clean up special tokens if they appear
            sent = sent.replace('sentence_start', '').replace('sentence_end', '').strip()

            results.append({'image_id': img_id, 'caption': sent})

        except Exception as e:
            print(f"Error generating for {fname}: {e}")

        count += 1
        if count % 50 == 0:
            print(f"Processed {count}/{total}")

    # Save predictions
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"Done! Predictions saved to {output_path}")

if __name__ == "__main__":
    main()