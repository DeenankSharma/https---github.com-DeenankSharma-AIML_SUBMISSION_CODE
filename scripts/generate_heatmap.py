import os
# FIX: Environment variables for TF 2.x
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import sys
import argparse
import numpy as np
import tensorflow as tf
tf.compat.v1.disable_eager_execution()

# Fix path to find src
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.append(project_root)

import src.caption_generator as cg
from src.utils import convert_index_sequence_to_sentence
from src.utils import vgg_addmean
from src.utils import bgr_to_rgb
from src.utils import plot_columns_dtdc

def run_pipeline(arguments):
    if arguments.get('alpha') is None:
        alpha = 2
    else:
        alpha = int(arguments.get('alpha'))

    approach = arguments['approach']

    # FIX: Added allow_pickle=True
    print("Loading vocabulary...")
    word_idx_mapping = np.load('data/dict_top_words_to_index.npy', allow_pickle=True).item()

    # create dictionary index to word
    idx_word_mapping = {v: k for k, v in word_idx_mapping.items()}

    # initialize cap gen class
    print("Initializing model...")
    cap_gen = cg.CaptionGenerator(
        path_to_pretrained_model=arguments['pretrained_model_folder'],
        )

    print(f"Processing image: {arguments['image_file']}")
    # propagate validation image through image captioning system
    outputs, cp, weights, val_img, am = cap_gen.get_outputs(
        arguments['image_file'],
        )

    # convert indices to captions
    # outputs['caption_indices'] is usually a list of arrays, zip helps unpack them
    caption_indices = list(zip(*outputs['caption_indices']))

    collect = []
    for c, caption in enumerate(caption_indices):
        collect.append(convert_index_sequence_to_sentence(
            [caption], idx_word_mapping, 'sentence_end'
            ))

    # prepare alphas
    alphas = np.array(outputs['a_'])

    # run dtd
    print(f"Running DTD with approach: {approach}...")
    relevances_c = cap_gen.run_dtd(
        outputs,
        cp,
        weights,
        val_img,
        approach,
        alpha=alpha,
        )

    # Post-process image for plotting (Add mean back, BGR->RGB)
    val_img = vgg_addmean(val_img)
    val_img = bgr_to_rgb(val_img)

    filename_only = os.path.basename(arguments['image_file']).split('.')[0]
    
    if approach == 'dtdc':
        save_name = f"{filename_only}_{approach}_alpha{alpha}"
    else:
        save_name = f"{filename_only}_{approach}"

    # plot
    print("Generating plot...")
    # Extract only the sentence (remove start/end tokens if present in string)
    full_sentence = collect[0][0]
    clean_sentence = ' '.join([w for w in full_sentence.split(' ') if w not in ['sentence_start', 'sentence_end']])

    plot_columns_dtdc(
        val_img[0],
        clean_sentence,
        alphas,
        relevances_c,
        save_name,
        approach,
        )

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # Input Arguments
    parser.add_argument(
      '--image-file',
      help='Path to a specific .jpg image',
      required=True
      )

    parser.add_argument(
      '--pretrained-model-folder',
      help='Folder where checkpoints are (e.g., training_job)',
      required=True
      )

    parser.add_argument(
      '--approach',
      help='DTD approach (dtda, dtdb, or dtdc). Use dtdc for Layerwise Relevance Propagation',
      required=True
      )

    parser.add_argument(
      '--alpha',
      help='Alpha value for DTD-C (default 2)',
      required=False,
      default=2
      )

    args = parser.parse_args()
    arguments = args.__dict__

    run_pipeline(arguments)