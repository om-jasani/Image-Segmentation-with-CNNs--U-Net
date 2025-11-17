# Knee Segmentation with U-Net

This project implements a U-Net model using PyTorch for automatic segmentation of knee joints from X-ray images.

## Project Structure

```
.
├── args.py              # Command-line argument parser
├── dataset.py           # Dataset class and data loading functions
├── evaluate.py          # Model evaluation and visualization script
├── main.py              # Main training script
├── model.py             # U-Net model architecture
├── trainer.py           # Training and validation functions
├── utils.py             # Utility functions (Dice loss/score)
├── test_on_unseen.py    # Test script for unseen data (no ground truth)
├── data/
│   ├── CSVs/
│   │   ├── train.csv       # Training data paths
│   │   ├── validation.csv  # Validation data paths
│   │   └── test.csv        # Test data paths (no masks)
│   ├── xrays/              # X-ray images (0-149.png)
│   └── masks/              # Segmentation masks (0-99.png)
├── session/                # Created after training
│   └── best_model.pth      # Best trained model weights
├── validation_images/      # Created after evaluation with visualization
└── my_test_results/        # Created after testing on unseen data
    └── overlays/           # Overlay visualizations
```

## Requirements

Install the required dependencies:

```bash
pip install torch torchvision opencv-python pandas matplotlib tqdm
```

## Dataset

- **Training data**: 80 images with masks
- **Validation data**: 20 images with masks (includes 20 from validation.csv)
- **Test data**: 50 images without masks (100-149.png)
- **Image size**: All images are resized to 256x256 pixels

## Usage

### 1. Training

To train the model from scratch:

```bash
python main.py
```

With custom parameters:

```bash
python main.py -epochs 30 -lr 0.001 -batch_size 16 -out_dir my_session
```

**Available arguments:**
- `-csv_dir`: Directory containing CSV files (default: `data/CSVs`)
- `-batch_size`: Batch size (choices: 16, 32, 64; default: 16)
- `-lr`: Learning rate (default: 0.001)
- `-wd`: Weight decay (default: 0.00001)
- `-epochs`: Number of training epochs (default: 35)
- `-out_dir`: Output directory for saving models (default: `session`)

The best model will be saved as `best_model.pth` in the output directory based on validation Dice score.

### 2. Evaluation

To evaluate a trained model:

```bash
python evaluate.py -csv_path data/CSVs/validation.csv -weights_path session/best_model.pth
```

With visualization:

```bash
python evaluate.py -csv_path data/CSVs/validation.csv -weights_path session/best_model.pth --num_visualize 5 --vis_output_dir validation_images
```

**Available arguments:**
- `-csv_path`: Path to the CSV file (required)
- `-weights_path`: Path to the model weights file (required)
- `-batch_size`: Batch size for evaluation (default: 16)
- `--num_visualize`: Number of images to visualize (default: 0)
- `--vis_output_dir`: Directory to save visualizations (default: `eval_visualizations`)

### 3. Testing on Unseen Data

To test the model on completely unseen data (images without ground truth masks):

```bash
python test_on_unseen.py -weights_path session/best_model.pth
```

With custom parameters:

```bash
python test_on_unseen.py -weights_path session/best_model.pth --num_visualize 5 --output_dir my_test_results
```

**Available arguments:**
- `-csv_path`: Path to test CSV file (default: `data/CSVs/test.csv`)
- `-weights_path`: Path to the model weights file (required)
- `-batch_size`: Batch size for prediction (default: 16)
- `--num_visualize`: Number of predictions to visualize (default: 10)
- `--output_dir`: Directory to save predictions (default: `test_predictions`)

**Output:**
- Side-by-side visualizations: Input X-Ray | Predicted Mask
- Overlay visualizations: Original image with red overlay showing predicted segmentation
- Saved in both `output_dir/` and `output_dir/overlays/` folders

## Model Architecture

- **Model**: U-Net with dynamic depth and width
- **Input channels**: 1 (grayscale X-ray images)
- **Output channels**: 1 (binary segmentation mask)
- **Default depth**: 7 layers
- **Default width**: 32 (doubled at each layer)
- **Activation**: ReLU with Batch Normalization

## Loss Function

Combined loss function:
- Binary Cross-Entropy with Logits Loss (BCEWithLogitsLoss)
- Dice Loss

## Evaluation Metrics

- **Dice Score**: Measures overlap between predicted and ground truth masks
- **Loss**: Combined BCE + Dice loss

## Training Process

1. Images and masks are loaded from CSV files
2. Images are resized to 256x256 and normalized to [0, 1]
3. Masks are binarized (threshold at 127)
4. Model is trained using Adam optimizer
5. Best model is saved based on validation Dice score
6. Training progress is printed for each epoch

## Example Output

```
Using device: cuda
Epoch 1/35 | Train Loss: 1.0638 | Val Loss: 4.6672 | Val Dice: 0.4637
  -> New best model saved with Dice score: 0.4637
Epoch 2/35 | Train Loss: 0.5666 | Val Loss: 6.6284 | Val Dice: 0.4753
  -> New best model saved with Dice score: 0.4753
...

## Workflow Summary

1. **Train** the model using `main.py` → saves best model to `session/best_model.pth`
2. **Evaluate** on validation set using `evaluate.py` → shows Dice score and loss
3. **Test** on unseen data using `test_on_unseen.py` → generates predictions on test images

## Notes

- The model automatically detects and uses CUDA if available
- Training data (0-99): Images with corresponding masks for supervised learning
- Validation data: Subset used to track model performance during training
- Test data (100-149): Images without masks to demonstrate real-world predictions
- **evaluate.py**: Shows quantitative metrics (Dice score, loss) on data with ground truth
- **test_on_unseen.py**: Generates visual predictions on data without ground truth (simulates real-world usage)