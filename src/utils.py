import matplotlib
matplotlib.use('Agg') # Fix: Use non-interactive backend to prevent crashes
import json
import numpy as np
import os
import matplotlib.pyplot as plt
import skimage.transform

def load_json(json_path):
    with open(json_path, 'r') as outfile:
        return json.load(outfile)

def convert_index_sequence_to_sentence(list_of_sequences, dict_idx_to_word, end_of_sentence_token=None):
    list_of_sentences = []
    for s, sequence in enumerate(list_of_sequences):
        temp = [dict_idx_to_word[i] for i in sequence]
        if end_of_sentence_token:
            try:
                eos_index = temp.index(end_of_sentence_token)
                temp = temp[:eos_index+1]
            except ValueError:
                pass
        list_of_sentences.append(' '.join(temp))
    return list_of_sentences

def heatmap(x):
    x = np.squeeze(x)
    x = np.sum(x, axis=2)

    x_pos = np.maximum(0, x)
    x_neg = np.minimum(0, x)

    # FIX: Avoid Divide by Zero warning
    x_pos_max = x_pos.max()
    if x_pos_max == 0:
        x_pos_max = 1e-9
    x_pos = x_pos / x_pos_max
    
    x_pos = x_pos[..., np.newaxis]
    r = 0.9 - np.clip(x_pos-0.3,0,0.7)/0.7*0.5
    g = 0.9 - np.clip(x_pos-0.0,0,0.3)/0.3*0.5 - np.clip(x_pos-0.3,0,0.7)/0.7*0.4
    b = 0.9 - np.clip(x_pos-0.0,0,0.3)/0.3*0.5 - np.clip(x_pos-0.3,0,0.7)/0.7*0.4

    x_neg = x_neg * -1.0
    
    # FIX: Avoid Divide by Zero warning
    x_neg_max = x_neg.max()
    if x_neg_max == 0:
        x_neg_max = 1e-9
    x_neg = x_neg / x_neg_max
    
    x_neg = x_neg[..., np.newaxis]
    r2 = 0.9 - np.clip(x_neg-0.0,0,0.3)/0.3*0.5 - np.clip(x_neg-0.3,0,0.7)/0.7*0.4
    g2 = 0.9 - np.clip(x_neg-0.0,0,0.3)/0.3*0.5 - np.clip(x_neg-0.3,0,0.7)/0.7*0.4
    b2 = 0.9 - np.clip(x_neg-0.3,0,0.7)/0.7*0.5

    return np.concatenate([r, g, b], axis=-1) + np.concatenate([r2, g2, b2], axis=-1)

def vgg_addmean(image_batch):
    vgg_mean = [103.939, 116.779, 123.68]
    img_trans = []
    for img in image_batch:
        blue, green, red = np.split(img, 3, 2)
        img_trans.append(np.concatenate([blue + vgg_mean[0], green + vgg_mean[1], red + vgg_mean[2]], 2))
    return np.array(img_trans)

def bgr_to_rgb(image_batch):
    img_trans = []
    for img in image_batch:
        img_trans.append(img[..., ::-1])
    return np.array(img_trans)

def plot_columns_dtdc(image, gen_caption, alphas, relevances_alpha, save_name, approach):
    if not os.path.isdir('results'):
        os.mkdir('results')

    words = gen_caption.split(' ')
    num_words = len(words)
    
    # Ensure image is in valid range [0, 255] to avoid Clipping warnings
    image = np.clip(image, 0, 255)
    
    fig = plt.figure(figsize=(8, 3 * num_words))

    # Plot original image at the top
    plt.subplot2grid(((num_words+1)*3+1, 3*2), (0, 0), colspan=3, rowspan=3)
    plt.imshow(image/255.0)
    plt.axis('off')
    plt.title("Original Image")

    # Plot images with attention weights
    for w, word in enumerate(words):
        # 1. Original Image (Left Column)
        plt.subplot2grid(((num_words+1)*3+1, 3*2), (w*3+4, 0), colspan=3, rowspan=3)
        plt.text(0, 0, '%s' % (word), color='black', backgroundcolor='white', fontsize=12)
        plt.imshow(image/255.0)

        # FIX: Index Error. Use min to ensure we don't go out of bounds.
        # We use 'w' instead of 'w+1' because alphas[0] usually corresponds to the first generated word.
        idx = min(w, len(alphas) - 1)
        
        # 2. Alpha Overlay
        alpha_current = alphas[idx].reshape(14, 14)
        
        target_shape = (alpha_current.shape[0] * 16, alpha_current.shape[1] * 16)
        alpha_img = skimage.transform.resize(alpha_current, target_shape, mode='reflect', anti_aliasing=True)
        
        plt.imshow(alpha_img, alpha=0.8, cmap='gray')
        plt.axis('off')
        if w == 0:
            plt.title('Attention (Alpha)', fontsize=10)

        # 3. Relevance Heatmap (Right Column)
        plt.subplot2grid(((num_words+1)*3+1, 3*2), (w*3+4, 3), colspan=3, rowspan=3)
        
        # FIX: Index Error for relevances as well
        idx_rel = min(w, len(relevances_alpha) - 1)
        rt_current = heatmap(relevances_alpha[idx_rel])
        
        plt.imshow(rt_current)
        plt.axis('off')
        if w == 0:
            plt.title('Relevance (LRP)', fontsize=10)

    output_path = os.path.join('results', save_name+'.pdf')
    fig.savefig(output_path, bbox_inches='tight')
    plt.close()

    print('Heatmap saved to %s' % output_path)