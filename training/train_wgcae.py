import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from tqdm import tqdm
import logging
from models.wgcae_model import WaveletGuidedCAE

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def auto_select_dataset():
    """Auto-select dataset: prefer processed, fallback to sample_data"""
    processed_path = 'dataset/processed/medical_dataset.npy'
    sample_raw_path = 'dataset/sample_data'
    
    if os.path.exists(processed_path):
        logger.info(f"Using processed dataset: {processed_path}")
        return processed_path
    
    elif os.path.exists(sample_raw_path):
        logger.info(f"Processed dataset missing. Auto-generating from sample data...")
        from data_preparation.prepare_dataset import prepare_medical_dataset
        generated_path = prepare_medical_dataset(
            raw_dir='dataset/sample_data', 
            processed_dir='dataset/processed'
        )
        if generated_path:
            logger.info(f"Generated sample dataset: {generated_path}")
            return generated_path
        else:
            raise FileNotFoundError("Could not generate sample dataset")
    
    else:
        logger.info("Generating synthetic sample dataset...")
        from data_preparation.generate_sample_dataset import generate_sample_dataset
        generate_sample_dataset()
        return auto_select_dataset()  # Retry after generation
    
    raise FileNotFoundError("No dataset available. Run data_preparation scripts first.")

def train_wgcae(epochs=50, batch_size=16, lr=1e-4, dataset_path=None, model_path='models/wgcae_model.pth'):
    """
    Train WG-CAE model with automatic dataset selection.
    
    Args:
        epochs: Number of training epochs
        batch_size: Batch size
        lr: Learning rate
        dataset_path: Auto-detected if None
        model_path: Path to save trained model
    """
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Auto-select dataset
    if dataset_path is None:
        dataset_path = auto_select_dataset()
    
    # Load dataset
    data = np.load(dataset_path)
    logger.info(f"Loaded dataset shape: {data.shape}")
    
# Create tensor dataset (fix channel dimension)
    data = np.moveaxis(data, -1, 1)  # (N,H,W,1) -> (N,1,H,W)
    dataset = TensorDataset(
        torch.FloatTensor(data),
        torch.FloatTensor(data)
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    
    # Initialize model
    model = WaveletGuidedCAE().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    # Training loop
    model.train()
    best_loss = float('inf')
    
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    
    for epoch in range(epochs):
        running_loss = 0.0
        progress_bar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{epochs}')
        
        for batch_idx, (images, targets) in enumerate(progress_bar):
            images, targets = images.to(device), targets.to(device)
            
            optimizer.zero_grad()
            recon, _ = model(images)
            loss = criterion(recon, targets)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
            progress_bar.set_postfix({
                'Loss': f'{loss.item():.6f}',
                'Avg': f'{running_loss/(batch_idx+1):.6f}'
            })
        
        epoch_loss = running_loss / len(dataloader)
        logger.info(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss:.6f}")
        
        # Save best model
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(model.state_dict(), model_path)
            logger.info(f"Saved best model: {model_path} (loss: {best_loss:.6f})")
    
    logger.info(f"Training completed. Best model: {model_path}")

if __name__ == '__main__':
    train_wgcae()

