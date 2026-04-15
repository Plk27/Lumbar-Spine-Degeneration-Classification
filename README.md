# Lumbar Spine Degeneration Classification

A PyTorch-based notebook project for classifying lumbar spine degeneration severity from DICOM images and predicting lesion coordinates. The pipeline covers data ingestion, DICOM preprocessing, dataset creation, model training, cross-validation, and sample prediction visualization.

## Project Overview

This project processes spinal MRI/CT DICOM series and trains convolutional neural networks to predict:

- Degeneration severity labels: `Normal/Mild`, `Moderate`, `Severe`
- Lesion coordinates within the image

The notebook demonstrates:

- Loading dataset metadata and coordinate annotations
- Converting DICOM pixel arrays to normalized NumPy image files
- Building a labeled dataset CSV with image coordinates
- Training and evaluating models using ResNet, EfficientNet, DenseNet, and MobileNet backbones
- Running k-fold validation and saving best model checkpoints
- Performing sample inference on new DICOM images

## Repository Structure

- `Lumbar Spine Degeneration Classification.ipynb` - Main project notebook
- `train_images/` - Raw DICOM study folders (expected input)
- `train_series_descriptions.csv` - DICOM series metadata
- `train_label_coordinates.csv` - Lesion coordinates and instance references
- `train.csv` - Target labels for classification
- `processed_images/` - Generated normalized NumPy images
- `final_dataset.csv` - Constructed dataset index for training
- `results.csv` - Evaluation summary output

## Key Components

### Data Processing
- `build_meta_obj()` builds a study/series metadata object from DICOM directories
- `preprocess_dataset()` reads DICOM files, normalizes pixel values, resizes them, and saves images as `.npy` files
- `create_dataset_csv()` maps coordinate labels and class labels to processed image files

### Model Architecture
- Shared `SpineModel` design with backbone feature extractor and separate heads for:
  - classification (`fc_class`)
  - coordinate regression (`fc_coord`)
- Backbones used via `timm`: `resnet18`, `efficientnet_b0`, `densenet121`, `mobilenetv3_small_100`

### Training & Evaluation
- Custom training loop with combined loss: `CrossEntropyLoss` + `MSELoss`
- Balanced class weighting for classification
- Early stopping and learning rate scheduling
- Metrics: accuracy, precision, recall, F1 score, Matthews correlation coefficient (MCC)
- K-fold validation support with best checkpoint saving

### Inference
- Loads a saved model checkpoint
- Normalizes and resizes a DICOM test image
- Predicts severity label and lesion coordinates
- Visualizes prediction on the image

## Usage

1. Install required dependencies in a Python environment.
2. Place raw DICOM data in `train_images/` and ensure CSV metadata files are available.
3. Open `Lumbar Spine Degeneration Classification.ipynb` in Jupyter Notebook or JupyterLab.
4. Run cells sequentially to preprocess data, build `final_dataset.csv`, train models, and evaluate performance.
5. Update `test_path` in the sample prediction section to point to a test DICOM file.

## Requirements

Recommended packages include:

- Python 3.8+ 
- `numpy`
- `pandas`
- `opencv-python`
- `pydicom`
- `torch`
- `torchvision`
- `timm`
- `scikit-learn`
- `matplotlib`
- `tqdm`

## Notes

- The notebook currently uses GPU if available (`DEVICE = "cuda" if torch.cuda.is_available() else "cpu"`).
- Coordinate predictions are normalized to image dimensions prior to training and visualization.
- Some cells are exploratory and include checks for missing files, class distribution, coordinate validity, and label mapping.
