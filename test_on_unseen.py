"""
Test script for unseen data (images without ground truth masks).
This demonstrates the model's real-world performance on completely new X-ray images.
"""
import argparse
import os
import torch
import pandas as pd
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from tqdm import tqdm

from dataset import Knee_dataset
from model import UNetLext


def get_test_args():
    """Parses command-line arguments for testing on unseen data."""
    parser = argparse.ArgumentParser(description='Test model on unseen data without masks')

    parser.add_argument('-csv_path', type=str, default='data/CSVs/test.csv',
                        help='Path to the test CSV file (images without masks).')
    parser.add_argument('-weights_path', type=str, required=True,
                        help='Path to the saved model weights (.pth file).')
    parser.add_argument('-batch_size', type=int, default=16,
                        help='Batch size for prediction.')
    parser.add_argument('--num_visualize', type=int, default=10,
                        help='Number of predictions to visualize. Default is 10.')
    parser.add_argument('--output_dir', type=str, default='test_predictions',
                        help='Directory to save prediction visualizations.')
    
    return parser.parse_args()


def save_test_visualization(image, pred_mask, output_path, image_name):
    """Saves visualization of input X-ray and predicted mask."""
    plt.figure(figsize=(12, 5))
    image = image.squeeze()
    pred_mask = pred_mask.squeeze()
    
    plt.subplot(1, 2, 1)
    plt.title(f"Input X-Ray: {image_name}", fontsize=12, fontweight='bold')
    plt.imshow(image, cmap="gray")
    plt.axis("off")
    
    plt.subplot(1, 2, 2)
    plt.title("Predicted Knee Segmentation", fontsize=12, fontweight='bold')
    plt.imshow(pred_mask, cmap="gray")
    plt.axis("off")
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def save_overlay_visualization(image, pred_mask, output_path, image_name):
    """Saves visualization with predicted mask overlayed on X-ray."""
    plt.figure(figsize=(12, 5))
    image = image.squeeze()
    pred_mask = pred_mask.squeeze()
    
    # Original image
    plt.subplot(1, 3, 1)
    plt.title("Input X-Ray", fontsize=11, fontweight='bold')
    plt.imshow(image, cmap="gray")
    plt.axis("off")
    
    # Predicted mask
    plt.subplot(1, 3, 2)
    plt.title("Predicted Mask", fontsize=11, fontweight='bold')
    plt.imshow(pred_mask, cmap="gray")
    plt.axis("off")
    
    # Overlay
    plt.subplot(1, 3, 3)
    plt.title("Overlay (Red = Prediction)", fontsize=11, fontweight='bold')
    plt.imshow(image, cmap="gray")
    plt.imshow(pred_mask, cmap="Reds", alpha=0.4)  # Red overlay for predicted region
    plt.axis("off")
    
    plt.suptitle(f"{image_name}", fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def test_on_unseen_data(model, loader, device, num_visualize, output_dir, test_df):
    """Run predictions on unseen test data and save visualizations."""
    model.eval()
    visualized_count = 0
    
    os.makedirs(output_dir, exist_ok=True)
    overlay_dir = os.path.join(output_dir, "overlays")
    os.makedirs(overlay_dir, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"TESTING ON UNSEEN DATA (No Ground Truth Masks)")
    print(f"{'='*60}")
    print(f"Total test images: {len(test_df)}")
    print(f"Generating predictions...")
    print(f"{'='*60}\n")
    
    batch_idx = 0
    with torch.no_grad():
        for data_batch in tqdm(loader, desc="Generating predictions"):
            images = data_batch['image'].to(device=device)
            
            # Generate predictions
            outputs = model(images)
            preds = (torch.sigmoid(outputs) > 0.5).float()
            
            # Save visualizations
            for i in range(images.size(0)):
                if visualized_count < num_visualize:
                    # Get image name from dataframe
                    image_idx = batch_idx * loader.batch_size + i
                    if image_idx < len(test_df):
                        image_path = test_df.iloc[image_idx]['xrays']
                        image_name = os.path.basename(image_path)
                        
                        # Save side-by-side comparison
                        output_path = os.path.join(output_dir, f"prediction_{visualized_count+1}_{image_name}")
                        save_test_visualization(
                            images[i].cpu(),
                            preds[i].cpu(),
                            output_path,
                            image_name
                        )
                        
                        # Save overlay version
                        overlay_path = os.path.join(overlay_dir, f"overlay_{visualized_count+1}_{image_name}")
                        save_overlay_visualization(
                            images[i].cpu(),
                            preds[i].cpu(),
                            overlay_path,
                            image_name
                        )
                        
                        visualized_count += 1
                else:
                    break
            
            batch_idx += 1
            
            if visualized_count >= num_visualize:
                break
    
    return visualized_count


def main():
    """Main function to run testing on unseen data."""
    args = get_test_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load test CSV
    try:
        test_df = pd.read_csv(args.csv_path)
        print(f"Loaded test data: {len(test_df)} images")
    except FileNotFoundError:
        print(f"Error: Test CSV file not found at {args.csv_path}")
        return

    # Create dataset and dataloader
    test_dataset = Knee_dataset(test_df)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Load model
    model = UNetLext(input_channels=1, output_channels=1, activation='relu')
    
    try:
        print(f"Loading model weights from: {args.weights_path}")
        model.load_state_dict(torch.load(args.weights_path, map_location=device))
        print("✓ Model loaded successfully")
    except Exception as e:
        print(f"Error loading model weights: {e}")
        return
        
    model.to(device)

    # Run predictions
    visualized_count = test_on_unseen_data(
        model, test_loader, device, args.num_visualize, args.output_dir, test_df
    )

    print(f"\n{'='*60}")
    print(f"TESTING COMPLETE!")
    print(f"{'='*60}")
    print(f"✓ Generated {visualized_count} predictions")
    print(f"✓ Saved visualizations to: {args.output_dir}/")
    print(f"✓ Saved overlay visualizations to: {args.output_dir}/overlays/")
    print(f"\nThese predictions demonstrate the model's performance on")
    print(f"completely unseen X-ray images without ground truth masks.")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
