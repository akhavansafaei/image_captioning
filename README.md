# Image Captioning with Deep Learning

This project implements multiple deep learning approaches for automatic image captioning using the Flickr30k dataset. The system generates natural language descriptions of images using encoder-decoder architectures with various decoder mechanisms.

## Project Overview

The project explores four different approaches to image captioning:

1. **LSTM-based Decoder** - Basic LSTM decoder with learned embeddings
2. **LSTM with GloVe Embeddings** - LSTM decoder using pre-trained GloVe word embeddings
3. **RNN-based Decoder** - Simple RNN decoder architecture
4. **Attention Mechanism** - LSTM decoder with attention mechanism for improved caption quality

## Architecture

### Encoder
- **Model**: VGG16 (pre-trained on ImageNet)
- **Frozen weights**: Yes (transfer learning)
- **Output**: 1000-dimensional feature vector
- **Input image size**: 300×300 pixels

### Decoders

#### 1. LSTM Decoder
- Embedding dimension: 512
- Hidden size: 512
- Number of layers: 1
- Output: Fully connected layers (512 → 1024 → 2048 → vocab_size)

#### 2. LSTM with GloVe Embeddings
- Pre-trained embeddings: GloVe 6B (50-dimensional)
- Frozen embeddings: Yes
- Vocabulary: 100,000 most common GloVe words + dataset vocabulary
- Same LSTM architecture as basic decoder

#### 3. RNN Decoder
- Similar architecture to LSTM but uses simple RNN cells
- Faster training but potentially lower performance

#### 4. Attention-based Decoder
- Attention dimension: 64 or 256
- Combines visual features with word embeddings at each time step
- Context-aware caption generation
- Better handling of long-range dependencies

## Dataset

**Flickr30k Dataset**
- Total images: ~31,000
- Captions per image: 5
- Total captions: ~158,000
- Train/Test split: 70/30

### Data Preprocessing
- Special tokens: `<PAD>`, `<UNK>`, `<SOS>`, `<EOS>`
- Maximum caption length: 30 tokens
- Vocabulary size: ~15,000 words (varies by approach)

## Installation & Setup

### Requirements
```bash
pip install torch torchvision
pip install matplotlib pillow
pip install nltk rouge-score
pip install pandas scikit-learn tqdm
pip install torchtext
```

### Dataset Download
The notebooks include automatic dataset download from Kaggle:
```python
kaggle datasets download -d hsankesara/flickr-image-dataset
```

Note: Requires Kaggle API credentials (`kaggle.json`)

## Training

### Hyperparameters
- **Batch size**: 32
- **Learning rate**: 0.001
- **Optimizer**: Adam
- **Loss function**: Cross-Entropy Loss
- **Epochs**: 10
- **Device**: CUDA (GPU recommended)

### Training Process
Each notebook follows this pattern:
1. Load and preprocess Flickr30k dataset
2. Create vocabulary and tokenize captions
3. Initialize encoder (VGG16) and decoder
4. Train model with periodic evaluation
5. Save model checkpoints
6. Generate captions on test set
7. Calculate evaluation metrics

## Evaluation Metrics

The models are evaluated using:

- **BLEU Score**: Measures n-gram overlap between generated and reference captions
- **ROUGE-1**: Unigram overlap
- **ROUGE-2**: Bigram overlap
- **ROUGE-L**: Longest common subsequence

### Results Summary

| Model | BLEU Score | ROUGE-1 | ROUGE-2 | ROUGE-L |
|-------|-----------|---------|---------|---------|
| LSTM | 0.0707 | 0.3792 | 0.1110 | 0.3591 |
| LSTM + GloVe | 0.0655 | 0.3684 | 0.1027 | 0.3467 |
| RNN | 0.0568 | 0.3445 | 0.0883 | 0.3269 |
| Attention (64) | Best* | Best* | Best* | Best* |

*Attention model shows superior performance based on training metrics

## Project Structure

```
image_captioning/
├── image_captioner_lstm_(4).ipynb              # LSTM decoder
├── image_captioner_lstm_glove_(1) (1).ipynb   # LSTM with GloVe
├── image_captioner_rnn(1).ipynb               # RNN decoder
├── image_captioner_attn_(2)(1) (3).ipynb      # Attention mechanism
├── captions_lstm.csv                          # LSTM generated captions
├── captions_lstm_embd.csv                     # GloVe LSTM captions
├── captions_rnn.csv                           # RNN generated captions
├── captions_attn_64.csv                       # Attention (64) captions
├── captions_attn_256.csv                      # Attention (256) captions
├── REPORT.docx                                # Detailed project report
├── New Microsoft Excel Worksheet.xlsx         # Results analysis
└── README.md                                  # This file
```

## Usage

### Training a Model

1. Open the desired notebook in Google Colab or Jupyter
2. Upload your `kaggle.json` file when prompted
3. Run all cells to:
   - Download dataset
   - Train the model
   - Evaluate on test set
   - Generate captions

### Generating Captions

```python
# Load trained model
enc_model.eval()
dec_model.eval()

# Load and preprocess image
image = Image.open('path/to/image.jpg')
tensor_img = transforms(image).unsqueeze(0).to(device)

# Generate caption
img_embed = enc_model(tensor_img)
caption_input = torch.LongTensor([[vocab['<SOS>']]]).to(device)
y_pred = dec_model(caption_input, img_embed)

# Decode caption
generated_caption_indices = torch.argmax(y_pred, dim=2)
caption = tensor_to_text(generated_caption_indices[0], inverse_vocab)
print(caption)
```

## Key Features

- **Transfer Learning**: Uses pre-trained VGG16 for robust image feature extraction
- **Multiple Architectures**: Compare LSTM, RNN, and attention-based approaches
- **Pre-trained Embeddings**: Option to use GloVe embeddings
- **Comprehensive Evaluation**: BLEU and ROUGE metrics
- **Visualization**: Random sample visualization with generated captions
- **Checkpoint Saving**: Models saved periodically during training

## Implementation Details

### Caption Preprocessing
```python
def caption_prep(column, max_len=30):
    # Creates vocabulary from captions
    # Tokenizes and pads sequences
    # Returns vocab, inverse_vocab, and tokens
```

### Custom Dataset Class
```python
class CustomData(Dataset):
    # Loads images and captions
    # Applies transformations
    # Returns image tensors and caption indices
```

### Model Components
- **Context Vector**: Transforms VGG16 output to decoder hidden state
- **Embedding Layer**: Converts word indices to dense vectors
- **Recurrent Layer**: LSTM/RNN for sequence modeling
- **Attention Module**: (Attention model only) Weighted combination of image features
- **Output Layer**: Multi-layer perceptron for vocabulary prediction

## Attention Mechanism

The attention-based model implements:
1. **Encoder Attention**: Linear transformation of image features
2. **Decoder Attention**: Linear transformation of decoder hidden state
3. **Attention Weights**: Softmax over combined features
4. **Context Vector**: Weighted sum of image features
5. **Concatenation**: Context + word embedding fed to LSTM

This allows the model to focus on different parts of the image while generating each word.

## Google Colab Integration

All notebooks are designed for Google Colab with:
- Google Drive mounting for model persistence
- Kaggle API integration for dataset download
- GPU acceleration (CUDA)
- Progress bars (tqdm) for training monitoring

## Future Improvements

- Implement beam search for better caption generation
- Add image preprocessing/augmentation
- Experiment with different CNN encoders (ResNet, EfficientNet)
- Try transformer-based architectures
- Implement caption diversity metrics
- Add inference-only script for production use

## References

- Dataset: [Flickr30k](https://www.kaggle.com/datasets/hsankesara/flickr-image-dataset)
- VGG16: Simonyan & Zisserman, 2014
- GloVe: Pennington et al., 2014
- Attention Mechanism: Bahdanau et al., 2015

## License

This project is for educational purposes. Please refer to the Flickr30k dataset license for data usage terms.

## Authors

Project developed for image captioning research and experimentation.
