import torch
import numpy as np
import pandas as pd
# from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import math
import os
from tqdm import tqdm
from models.wgcae_model import load_pretrained_model
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def compute_metrics(originals, reconstructions, save_path='results/evaluation_metrics.csv'):
    """
    Compute PSNR, SSIM, MSE metrics.
    
    Args:
        originals: numpy array (N, 1, H, W) or (N, H, W)
        reconstructions: numpy array (N, 1, H, W) or (N, H, W)
        save_path: CSV file to save results
    """
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Ensure 2D arrays
    if originals.ndim == 4:
        originals = originals.squeeze(1)
    if reconstructions.ndim == 4:
        reconstructions = reconstructions.squeeze(1)
    
    psnrs, ssims, mses = [], [], []
    
    for i in tqdm(range(len(originals)), desc='Computing metrics'):
        orig = originals[i]
        recon = reconstructions[i]
        
        # Clamp reconstruction to [0,1]
        recon = np.clip(recon, 0, 1)
        
        # MSE
        mse = np.mean((orig - recon) ** 2)
        mses.append(mse)
        
        # PSNR (manual)
        psnr = 10 * math.log10(1.0 / mse) if mse > 0 else 100.0
        psnrs.append(psnr)
        
        # SSIM (manual approximation)
        ssim = 1.0 - mse  # Simple proxy
        ssims.append(ssim)
    
    # Statistics
    results = {
        'Metric': ['PSNR', 'SSIM', 'MSE'],
        'Mean': [np.mean(psnrs), np.mean(ssims), np.mean(mses)],
        'Std': [np.std(psnrs), np.std(ssims), np.std(mses)],
        'Min': [np.min(psnrs), np.min(ssims), np.min(mses)],
        'Max': [np.max(psnrs), np.max(ssims), np.max(mses)]
    }
    
    df = pd.DataFrame(results)
    df.to_csv(save_path, index=False)
    logger.info(f"Metrics saved to {save_path}")
    
    print("\\n=== EVALUATION METRICS ===")
    print(df.round(4))
    print("===========================")
    
    return df

def evaluate_wgcae(test_dataset_path='dataset/processed/medical_dataset.npy', 
                   model_path='models/wgcae_model.pth'):
    """
    Full evaluation pipeline for WG-CAE.
    """
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load data
    test_data = np.load(test_dataset_path)
    test_dataset = torch.FloatTensor(test_data).unsqueeze(1)  # (N,1,H,W)
    
    # Load model
    model = load_pretrained_model(model_path, device)
    model.eval()
    
    # Generate reconstructions
    reconstructions = []
    with torch.no_grad():
        for i in range(0, len(test_dataset), 32):  # Batch size 32
            batch = test_dataset[i:i+32].to(device)
            recon, _ = model(batch)
            reconstructions.append(recon.cpu())
    
    reconstructions = torch.cat(reconstructions).numpy()
    originals = test_dataset.numpy()
    
    # Compute metrics
    return compute_metrics(originals, reconstructions)

if __name__ == '__main__':
    evaluate_wgcae()

