
# Word-Level Language Model using LSTM and TensorFlow

## Overview

This project implements a Word-Level Language Model (LM) using TensorFlow and LSTM networks trained on a large Wikipedia text dataset. The model learns word-level patterns and generates coherent English text by predicting the next word given a sequence of previous words.

Unlike character-level language models that generate text character by character, this model works at the word level, allowing it to capture higher-level semantic and grammatical relationships.

## Dataset and Text Processing

The model is trained on a combined Wikipedia text dataset [(Plain text Wikipedia (SimpleEnglish))](https://www.kaggle.com/datasets/ffatty/plain-text-wikipedia-simpleenglish). The raw text is first loaded and processed using TensorFlow's `TextVectorization` layer.

`TextVectorization` serves as the tokenization and vocabulary-building component of the pipeline. Its purpose is to automatically preprocess raw text and convert words into numerical indices that neural networks can understand.

The vectorizer performs several preprocessing steps:

- Lowercasing
- Punctuation removal
- Whitespace-based tokenization
- Vocabulary creation with a maximum size of 20,000 words
- Word-to-index integer mapping

The adapt() method scans the dataset and learns the vocabulary based on word frequency. After adaptation, the vectorizer can directly transform raw text into sequences of integer token IDs.

Vocabulary mappings are also created for convenience:

- word → index (word_to_idx)
- index → word (idx_to_word)

These mappings are later used during both training and text generation.

## Sequence Creation and Dataset Preparation

The entire corpus is converted into word indices using the trained vectorizer.

A sliding window approach is used to create training samples. For each position in the text:

- Previous words form the input sequence
- The next word becomes the prediction target

Using a sequence length of 20, sequences are padded using post-padding to maintain compatibility with cuDNN-accelerated LSTM training.

Training pairs are created as:

- X → all words except the final token
- Y → final word of the sequence

Padding targets are removed to avoid training the model to predict padding tokens.

The data is then converted into a tf.data.Dataset pipeline with:

- Shuffling
- Mini-batching (batch_size=128)
- Prefetching (AUTOTUNE) for faster training

## Model Architecture

The language model is built using TensorFlow's Functional API.

Architecture:

1. Embedding Layer
    - Converts word indices into dense vector representations
    - Uses mask_zero=True to ignore padded tokens
2. Stacked LSTM Layers
    - First LSTM:
        - `return_sequences=True`
        - Produces output for every timestep
    - Second LSTM:
        - Uses only the final hidden state
        - Captures sequence-level context
3. Dense Output Layer
    - Produces vocabulary-sized logits
    - Predicts probability distribution over all words

The model uses:

- Adam optimizer
- SparseCategoricalCrossentropy
- `from_logits=True`

for efficient training.

## Training

The model is trained for 5 epochs on the prepared dataset.

Training objective:

- Given previous `seq_length` no. of words, predict the next word.

Since the model outputs logits instead of softmax probabilities, training remains numerically stable and works efficiently with TensorFlow loss functions.

## Text Generation (Inference)

After training, the model generates text using an autoregressive inference loop.

Generation process:

1. Start with a seed text
2. Convert text into tokens using the trained TextVectorization layer
3. Keep the most recent `seq_length` words
4. Predict next-word logits
5. Apply temperature scaling
6. Sample the next word using `tf.random.categorical()`
7. Append the predicted word and repeat

This probabilistic sampling approach creates more diverse and natural text compared to deterministic `argmax` decoding.

Temperature controls randomness:

- Low temperature → safer, repetitive text
- High temperature → more creative but noisy text

## Model Saving

After training, the model is saved using:

`model.save('word_level_LM.keras')`

This allows the trained language model to be reloaded later for inference or further fine-tuning.