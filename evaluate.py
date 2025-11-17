import argparse
import os
import torch
import torch.nn as nn
import pandas as pd
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from tqdm import tqdm

from dataset import Knee_dataset
from model import UNetLext
from utils import dice_loss_from_logits, dice_score_from_logits


def get_eval_args():
    """Parses command-line arguments for the evaluation script."""
    parser = argparse.ArgumentParser(description='Model evaluation and visualization')

    # Required Arguments
    parser.add_argument('-csv_path', type=str, required=True,
                        help='Path to the test/validation CSV file.')
    parser.add_argument('-weights_path', type=str, required=True,
                        help='Path to the saved model weights (.pth file).')

    # Evaluation & Dataloader Arguments
    parser.add_argument('-batch_size', type=int, default=16,
                        help='Batch size for efficient evaluation.')

    parser.add_argument('--num_visualize', type=int, default=0,
                        help='Number of images to visualize. Default is 0 (no visualization).')
    
    parser.add_argument('--vis_output_dir', type=str, default='eval_visualizations',
                        help='Directory to save visualization images.')
    return parser.parse_args()


def save_visualization(image, gt_mask, pred_mask, output_path):
    """Saves a side-by-side comparison of image, ground truth, and prediction."""
    plt.figure(figsize=(15, 5))
    image = image.squeeze()
    gt_mask = gt_mask.squeeze()
    pred_mask = pred_mask.squeeze()
    
    plt.subplot(1, 3, 1)
    plt.title("Input X-Ray")
    plt.imshow(image, cmap="gray")
    plt.axis("off")
    
    plt.subplot(1, 3, 2)
    plt.title("True Mask")
    plt.imshow(gt_mask, cmap="gray")
    plt.axis("off")
    
    plt.subplot(1, 3, 3)
    plt.title("Predicted Mask")
    plt.imshow(pred_mask, cmap="gray")
    plt.axis("off")
    
    plt.savefig(output_path)
    plt.close()


def evaluate(model, loader, device, num_visualize=0, vis_output_dir='visualizations'):
    """Evaluates the model and optionally saves visualizations."""
    model.eval()
    total_loss = 0.0
    total_dice = 0.0
    visualized_count = 0
    bce_loss_fn = nn.BCEWithLogitsLoss()
    
    if num_visualize > 0:
        os.makedirs(vis_output_dir, exist_ok=True)

    with torch.no_grad():
        for data_batch in tqdm(loader, desc="Evaluating"):
            images = data_batch['image'].to(device=device)
            masks = data_batch['mask'].to(device=device)
            
            outputs = model(images)
            loss = bce_loss_fn(outputs, masks) + dice_loss_from_logits(outputs, masks)
            total_loss += loss.item()
            total_dice += dice_score_from_logits(outputs, masks)

            if visualized_count < num_visualize:
                preds = (torch.sigmoid(outputs) > 0.5).float()
                for i in range(images.size(0)):
                    if visualized_count < num_visualize:
                        save_visualization(
                            images[i].cpu(),
                            masks[i].cpu(),
                            preds[i].cpu(),
                            os.path.join(vis_output_dir, f"sample_{visualized_count+1}.png")
                        )
                        visualized_count += 1
                    else:
                        break
    
    avg_loss = total_loss / len(loader)
    avg_dice = total_dice / len(loader)

    return avg_loss, avg_dice, visualized_count


def main():
    """Main function to run the evaluation."""
    args = get_eval_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    try:
        eval_df = pd.read_csv(args.csv_path)
    except FileNotFoundError:
        print(f"Error: Evaluation CSV file not found at {args.csv_path}")
        return

    eval_dataset = Knee_dataset(eval_df)
    eval_loader = DataLoader(eval_dataset, batch_size=args.batch_size, shuffle=False)
    
    model = UNetLext(input_channels=1, output_channels=1, activation='relu')
    
    try:
        model.load_state_dict(torch.load(args.weights_path, map_location=device))
    except Exception as e:
        print(f"Error loading model weights: {e}")
        return
        
    model.to(device)

    avg_loss, avg_dice, visualized_count = evaluate(
        model, eval_loader, device, args.num_visualize, args.vis_output_dir
    )

    print("\n--- Quantitative Evaluation Results ---")
    print(f"Average Loss:       {avg_loss:.4f}")
    print(f"Average Dice Score: {avg_dice:.4f}")
    print("---------------------------------------")

    if args.num_visualize > 0:
        print(f"\nSaved {visualized_count} visualizations to the '{args.vis_output_dir}/' directory.")


if __name__ == '__main__':
    main()
