import tensorflow as tf
import numpy as np
import os

def generate_vgg16_npy():
    print("Downloading VGG16 model (approx 50MB)...")
    # Load pre-trained VGG16 model (without fully connected layers)
    # We use standard Keras here to fetch the weights easily
    model = tf.keras.applications.VGG16(weights='imagenet', include_top=False)
    
    print("Loaded VGG16 model. Remapping layers...")
    
    weights_dict = {}
    
    for layer in model.layers:
        if 'conv' in layer.name:
            # Keras name format: 'block1_conv1'
            # Target name format: 'conv1_1'
            
            # logic: extract the numbers
            # block1_conv1 -> block_num=1, conv_num=1
            parts = layer.name.split('_')
            block_part = parts[0] # 'block1'
            conv_part = parts[1]  # 'conv1'
            
            block_num = block_part.replace('block', '')
            conv_num = conv_part.replace('conv', '')
            
            target_name = f"conv{block_num}_{conv_num}"
            
            # Get weights and biases
            # layer.get_weights() returns [kernel, bias]
            w, b = layer.get_weights()
            
            weights_dict[target_name] = [w, b]
            print(f"Mapped {layer.name} -> {target_name} \t| W: {w.shape}, b: {b.shape}")

    # Save to .npy
    # Ensuring data directory exists
    if not os.path.exists('data'):
        os.makedirs('data')

    save_path = 'data/vgg16.npy'
    np.save(save_path, weights_dict)
    print(f"\nSuccess! Saved weights to {save_path}")

if __name__ == "__main__":
    generate_vgg16_npy()