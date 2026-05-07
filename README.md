# Waste Products Classifier

A notebook project for classifying waste images into recyclable and non-recyclable categories using deep learning and transfer learning.

## Techniques

- TensorFlow and Keras for model building, training, and evaluation
- Transfer learning with `VGG16` pre-trained on ImageNet
- Feature extraction from the frozen VGG16 backbone
- Fine-tuning the top VGG16 layers for better waste image classification
- Image data augmentation for training robustness (rescaling, horizontal flips, shifts)
- Binary classification with a sigmoid output for two classes: `O` and `R`

## Model architecture

```
Input(shape=(150, 150, 3))
|
VGG16 backbone (pre-trained on ImageNet, include_top=False)
|
Flatten()
|
Dense(512, activation='relu')
|
Dropout(0.3)
|
Dense(512, activation='relu')
|
Dropout(0.3)
|
Dense(1, activation='sigmoid')
```

## Structure

```
o-vs-r-split/
└── train
    ├── O
    └── R
└── test
    ├── O
    └── R
```

- `Waste Products Classifier.ipynb` — main workflow, dataset loading, model creation, training, and evaluation
- `o-vs-r-split/` — dataset folders for training and testing

## Usage

Open `Waste Products Classifier.ipynb` in Jupyter or Colab and run the cells.
