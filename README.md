# Arabic Sign Language to Text and Speech

An integrated computer vision and deep learning system that recognizes Arabic Sign Language (ArSL) signs from a camera and converts them into Arabic text and spoken audio.

**Graduation Project 2** · Electrical Engineering Department
Al-Huson University College · Al-Balqa Applied University (BAU) · June 2026

## Team

- Doaa Rababah
- Tamara Qawasmeh
- Batool Khatatbeh


**Supervisor:** Dr. Ala'eddin Masadeh

## Overview

Sign language is the main way deaf and hard-of-hearing people communicate, but most hearing people don't know it. This project uses a standard camera (no gloves or special sensors) to recognize signs and output them as Arabic text and speech in real time.

## Features

- Recognition of **502 Arabic sign classes** (KARSL-502 dataset)
- Transfer learning with **MobileNetV2** (ImageNet weights)
- Live webcam translation through a web dashboard (HTML5, Tailwind CSS, JavaScript) connected to a Google Colab backend
- Text display with a confidence score for each prediction
- Arabic text-to-speech using **gTTS**
- History log of previous translations

## Results

| Metric | Value |
|---|---|
| Classes | 502 |
| Peak validation accuracy | ~93% |
| Data split | 80% training / 20% validation |

Example live predictions reached confidence scores between 93% and 99% in controlled conditions. The system can still misclassify some signs, especially with unusual hand angles or finger occlusion. See Chapter 4 of the report for details.

## Model Architecture

- Backbone: MobileNetV2 (pre-trained on ImageNet)
- Head: GlobalAveragePooling2D → BatchNormalization → Dropout (0.4 / 0.3) → Dense (Softmax, 502 classes)
- Training: two phases. First the head is trained with Adam (lr = 1e-3), then the last 40 backbone layers are fine-tuned (lr = 1e-5).
- Augmentation: random rotation and zoom
- Callbacks: EarlyStopping, ReduceLROnPlateau

## Tech Stack

Python · TensorFlow / Keras · MobileNetV2 · gTTS · NumPy · Matplotlib · KaggleHub · TensorFlow Lite · Google Colab

## Dataset

This project uses the **KARSL-502** dataset. It is not included in this repository because of its size.

Download it here: https://www.kaggle.com/datasets/yousefdotpy/karsl-502

## Repository Structure

```
.
├── notebooks/
│   └── arsl_training.ipynb       # training + web interface
├── report/
│   └── Graduation_Project_2.pdf  # full project report
└── README.md
```

## How to Run

1. Open the notebook in Google Colab: `notebooks/arsl_training.ipynb`
2. Set the runtime to **GPU** (Runtime → Change runtime type).
3. Add your Kaggle credentials (do not commit them), then run the cells to download the dataset.
4. Run the training cells.
5. Run the interface cell, allow camera access in the browser, and start live translation.

## Limitations

- Recognizes **isolated signs only**, not continuous signing
- Trained on images, so it does not use hand keypoints or facial expressions
- Accuracy drops with new angles, backgrounds, or lighting

## Future Work

- Larger and more diverse ArSL datasets
- Continuous sign translation using LSTM or Transformer models
- Hybrid local + cloud architecture
- Mobile deployment with TensorFlow Lite

## Report

The full report is in the `report/` folder.

## License

MIT License

## Acknowledgments

Thanks to Dr. Ala'eddin Masadeh for supervision, and to the creators of the KARSL-502 dataset.
