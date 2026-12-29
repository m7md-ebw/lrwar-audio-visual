# Audio-visual Arabic word recognition (LRW-AR)

Compares audio-only, visual-only and audio-visual recognition of 100 Arabic words, with clean and noisy audio.

## Run on Google Colab (T4 GPU)
1. Run `1_training.ipynb`. It downloads the dataset, trains both models and saves them to `MyDrive/speech_project`.
2. Run `2_testing.ipynb` with the same Drive. It writes the results to the same folder.

Training takes a few hours. Video training resumes after a disconnect. If Colab stops during the audio epochs, delete `audio_model.pt` before running again.

## Test accuracy (%)
| Noise | Audio | Video | Audio + video |
|---|---|---|---|
| Clean | 99.25 | 81.96 | 99.25 |
| 10 dB | 98.29 | 81.96 | 98.74 |
| 0 dB | 65.08 | 81.96 | 90.70 |
| -5 dB | 13.47 | 81.96 | 83.52 |

## Models
- Audio: frozen Whisper-small encoder + classifier
- Video: 3D convolution + ResNet-18 + BiGRU on mouth crops
- Fusion: weighted sum of log probabilities, weight chosen on the validation set

## Dataset
LRW-AR by Daou et al. (https://github.com/crns-smartvision/lrwar, https://osf.io/rz49x). The dataset is not included here. This implementation is independent of the authors' code.

Daou, Ben-Hamadou, Rekik, Kallel. *Cross-Attention Fusion of Visual and Geometric Features for Large-Vocabulary Arabic Lipreading.* Technologies 13(1), 26, 2025.
