import os
# FIX: Force protobuf to use Python implementation
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import sys
# Add the parent directory to the path so we can import 'src'
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

import numpy as np
import tensorflow as tf
tf.compat.v1.disable_eager_execution() 
import argparse

from src.model import build_model
from tools.convert_to_tfrecords import read_and_decode_example


class Train(object):
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

        print(f"Loading dictionary from {self.dict_file}...")
        self.dict_top_words_to_index = np.load(self.dict_file, allow_pickle=True).item()

        # create dictionary index to word
        self.dict_index_to_top_words = {v: k for k, v in self.dict_top_words_to_index.items()}

        self.num_words = len(self.dict_top_words_to_index)

        print(f"Loading bias from {self.bias_file}...")
        self.word_bias_init = np.load(self.bias_file, allow_pickle=True)

        # load word embeddings
        self.tf_initialize_word_embeddings()
        print('word embeddings randomly initialized')

        # training set: initialize .tfrecords reader and tf batch variables
        print('initialize .tfrecords from: '+self.train_file)
        self.image_train, self.label_train, self.id_train = read_and_decode_example(
            self.train_file, self.max_sequence_len, self.num_epochs,
            )

        self.image_batch_train, self.label_batch_train = tf.compat.v1.train.shuffle_batch(
            [self.image_train, self.label_train],
            batch_size=self.batch_size,
            capacity=self.min_after_dequeue + 3 * self.batch_size,
            min_after_dequeue=self.min_after_dequeue,
            )

        # load pre-trained CNN weights
        print(f"Loading weights from {self.weights_file}...")
        self.weights_dict = np.load(self.weights_file, allow_pickle=True, encoding='latin1').item()

        # run training
        self.train()

    def tf_initialize_word_embeddings(self):
        with tf.compat.v1.variable_scope('word_embeddings'):
            self.embedding_matrix = tf.compat.v1.get_variable(
                'emb_matrix', initializer=tf.random.uniform(
                    shape=[self.num_words, self.emb_dim]), dtype=tf.float32,
                    )

    def train(self):
        batch_loss, _ = build_model(
            self.max_sequence_len,
            self.batch_size,
            self.image_batch_train,
            self.label_batch_train,
            self.weights_dict,
            self.layer_to_extract,
            self.hidden_state_dim,
            self.emb_dim,
            self.num_words,
            self.word_bias_init,
            self.dropout_lstm_init,
            self.dropout_lstm,
            self.dict_top_words_to_index,
            self.start_of_sentence_token,
            self.embedding_matrix,
            self.alpha_regularization,
            )

        lstm_vars = tf.compat.v1.get_collection(
            tf.compat.v1.GraphKeys.TRAINABLE_VARIABLES, scope='lstm_and_attention',
            )

        word_emb_vars = tf.compat.v1.get_collection(
            tf.compat.v1.GraphKeys.TRAINABLE_VARIABLES, scope='word_embeddings',
            )

        # define separate train steps for lstm and soft attention scope
        train_step = tf.compat.v1.train.AdamOptimizer(self.learning_rate).minimize(
            batch_loss, var_list=lstm_vars,
            )

        train_step2 = tf.compat.v1.train.AdamOptimizer(self.learning_rate).minimize(
            batch_loss, var_list=word_emb_vars,
            )

        with tf.compat.v1.Session() as sess:
            saver = tf.compat.v1.train.Saver(max_to_keep=20)
            init = tf.group(tf.compat.v1.local_variables_initializer(),
                            tf.compat.v1.global_variables_initializer())
            sess.run(init)

            coord = tf.compat.v1.train.Coordinator()
            tf.compat.v1.train.start_queue_runners(coord=coord)
            # REMOVED: TensorBoard histogram loop
            # REMOVED: TensorBoard FileWriter

            i = 0
            try:
                print('start training...')
                while not coord.should_stop():
                    i += 1
                    epoch = 1 + (self.batch_size * i) / (self.num_epochs * 3000)
                    
                    # REMOVED: merged_train from sess.run
                    _, _, loss_val = sess.run(
                        [train_step, train_step2, batch_loss],
                        )
                    
                    # REMOVED: train_writer.add_summary
                    
                    # Print progress every 10 steps
                    if i % 10 == 0:
                        print('train set: epoch %s batch %s: Loss %s' % (epoch, i, loss_val))

                    if i % 100 == 0:
                        saver.save(sess, self.job_dir+'/model.ckpt', i)

            except tf.errors.OutOfRangeError:
                print('training finished, input queue is empty')
            finally:
                coord.request_stop()

            coord.request_stop()
            sess.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-file', required=True)
    parser.add_argument('--job-dir', required=True)
    parser.add_argument('--weights-file', required=True)
    parser.add_argument('--bias-file', required=True)
    parser.add_argument('--dict-file', required=True)

    args = parser.parse_args()
    arguments = args.__dict__

    params = {
        'batch_size': 16,
        'min_after_dequeue': 500,
        'num_epochs': 25,
        'learning_rate': 0.001,
        'dropout_lstm': 0.75,
        'dropout_lstm_init': 0,
        'alpha_regularization': 1.0,
        'hidden_state_dim': 1024,
        'weights_file': '',
        'layer_to_extract': 'conv5_3',
        'emb_dim': 512,
        'word_frequency_threshold': 10,
        'max_sequence_len': 16,
        'start_of_sentence_token': 'sentence_start',
        'end_of_sentence_token': 'sentence_end',
        }

    for key, value in arguments.items():
        params[key] = value

    Train(**params)