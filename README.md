# Oxford-IIIT Pet: MobileNetV3-Small Transfer Learning

## Project Overview

This project compares three approaches for classifying images from the Oxford-IIIT Pet dataset using a pretrained MobileNetV3-Small model:

1. Full fine-tuning of MobileNetV3-Small.
2. Frozen feature extractor with a trainable classifier.
3. Frozen feature extraction followed by an RBF-SVM classifier.

The objective is to compare their classification performance using accuracy, macro-F1, confusion matrices and training or feature-extraction time.

## Dataset, Citation and License

Dataset: [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/)

The dataset contains 7,349 images from 37 breeds (25 dog breeds and 12 cat breeds), with official trainval and test partitions.

The official dataset page states that the dataset is available under the Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0) license. Image copyright remains with the original owners.

The dataset is downloaded using `torchvision.datasets.OxfordIIITPet`. Dataset images are not included in this repository.

**Citation:**

Parkhi, O. M., Vedaldi, A., Zisserman, A., & Jawahar, C. V. (2012). Cats and Dogs. IEEE Conference on Computer Vision and Pattern Recognition (CVPR).

## Project Structure

- `src/experiment.py` — main experiment script.
- `src/check_dataset.py` — dataset verification script.
- `data/` — downloaded dataset.
- `checkpoints/` — saved model checkpoints.
- `results_test/` — generated metrics, class counts, confusion matrices, classification reports, prediction examples and experiment metadata.
- `README.md` — project documentation.
- `requirements.txt` — Python dependencies.

## Experimental Setup

The official trainval partition is split into training and validation subsets using an 80/20 stratified split by breed. Random seed 42 is used.

The official test partition is kept separate and is not used for model selection.

All neural approaches use pretrained MobileNetV3-Small ImageNet weights. The final classifier layer is adapted for 37 output classes.

### Approach 1: Full Fine-Tuning

All model parameters are trainable. The model is optimized using AdamW, cross-entropy loss and a learning rate of 0.0001.

### Approach 2: Frozen Feature Extractor

The convolutional feature extractor is frozen, while the classifier layers are trainable. AdamW, cross-entropy loss and a learning rate of 0.001 are used.

### Approach 3: Frozen Features + RBF-SVM

A frozen MobileNetV3-Small feature extractor generates 576-dimensional feature vectors. A StandardScaler and RBF-SVM are used for classification.

The SVM regularization parameter C is selected from 0.1, 1, 10 and 100 using validation macro-F1. The scaler is fitted using training features only.

## Training Configuration and Actual Run

The submitted experiment was executed with:

- Maximum epochs: 1
- Batch size: 8
- Random seed: 42
- Device: CPU
- Validation checkpoint selection: macro-F1
- Neural optimizer: AdamW
- Neural loss: Cross-entropy
- SVM kernel: RBF
- Selected SVM C: 10

The one-epoch configuration was used for the completed run on the available CPU hardware. The reported results must therefore be interpreted as a limited experimental comparison rather than a fully converged training study.

## Results

The test metrics are available in `results_test/summary_metrics.csv`.

| Approach | Test Accuracy | Test Macro-F1 |
|---|---:|---:|
| Full Fine-Tuning | 62.58% | 60.88% |
| Classifier Head Only | 80.73% | 80.09% |
| Frozen Features + RBF-SVM | 85.75% | 85.56% |

The frozen-feature RBF-SVM achieved the highest test accuracy and macro-F1 in this experiment.

The detailed classification reports, confusion matrices and prediction examples for all three approaches are saved in `results_test/`.

## Software Environment

The completed experiment recorded the following environment:

- Python: 3.10.5
- PyTorch: 2.14.1+cpu
- TorchVision: 0.29.2+cpu
- NumPy: 2.2.6
- Scikit-learn: 1.7.2
- Device: CPU
- Random seed: 42

The exact environment metadata is stored in `results_test/environment.json`.

## Reproducing the Experiment

From the project root, activate the virtual environment and install the dependencies:

```bash
pip install -r requirements.txt
```

Run the completed experiment configuration using:

```bash
python src/experiment.py --data-dir data --output-dir results_test --epochs 1 --batch-size 8
```

The script downloads the dataset if it is not already available and generates the experiment outputs.

## Reproducibility and Limitations

Random seeds are set to 42. Deterministic algorithms are requested with `warn_only=True`. Exact bitwise reproducibility is not guaranteed across hardware and software environments.

The experiment uses a single stratified train-validation split and a one-epoch neural training configuration. These limitations should be considered when interpreting the results.

The test partition is kept separate from validation-based model and hyperparameter selection.

The dataset images should not be redistributed in the project repository.