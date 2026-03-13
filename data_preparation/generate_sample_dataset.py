import os
import cv2
import numpy as np
from tqdm import tqdm
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def generate_medical_pattern(shape=(256, 256), pattern_type='brain_mri'):
    """Generate synthetic medical image pattern"""
    img = np.random.normal(0.5, 0.1, shape).astype(np.float32)
    
    if pattern_type == 'brain_mri':
        # Brain-like: elliptical structures + ventricles
        cv2.ellipse(img, (128, 100), (60, 80), 0, 0, 360, 0.3, -1)
        cv2.ellipse(img, (128, 160), (40, 20), 0, 0, 360, 0.8, -1)
        cv2.circle(img, (100, 120), 25, 0.2, -1)
        cv2.circle(img, (155, 120), 20, 0.2, -1)
        
    elif pattern_type == 'lung_ct':
        # Lung CT: bronchial tree + nodules
        cv2.rectangle(img, (80, 60), (175, 195), 0.25, -1)
        cv2.line(img, (127, 60), (127, 195), 0.4, 3)
        cv2.ellipse(img, (100, 120), (15, 25), 30, 0, 360, 0.7, -1)
        cv2.circle(img, (160, 140), 12, 0.75, -1)
        cv2.circle(img, (110, 170), 8, 0.65, -1)
        
    elif pattern_type == 'chest_xray':
        # Chest X-ray: ribs + heart + diaphragm
        # Ribs
        for i in range(5):
            cv2.line(img, (50+20*i, 80), (200-15*i, 120), 0.35, 4)
        # Heart
        cv2.ellipse(img, (130, 160), (35, 50), 0, 0, 360, 0.25, -1)
        # Diaphragm
        cv2.ellipse(img, (128, 220), (100, 30), 0, 180, 360, 0.4, -1)
        
    elif pattern_type == 'dermoscopy':
        # Skin lesion: irregular border + pigment network
        cv2.ellipse(img, (128, 128), (60, 70), -15, 0, 360, 0.7, -1)
        cv2.circle(img, (110, 115), 30, 0.4, -1)
        cv2.circle(img, (145, 140), 18, 0.45, -1)
        # Pigment network
        for i in range(0, 256, 20):
            cv2.line(img, (i, 0), (i, 255), 0.85, 1)
        for i in range(0, 256, 22):
            cv2.line(img, (0, i), (255, i), 0.88, 1)
    
    # Add gaussian noise
    noise = np.random.normal(0, 0.02, shape)
    img = np.clip(img + noise, 0, 1)
    
    # Apply realistic blur
    img = cv2.GaussianBlur(img, (3, 3), 0.8)
    
    return img

def generate_sample_dataset(sample_dir='dataset/sample_data', n_images_per_dataset=20, img_size=(256, 256)):
    """
    Generate synthetic medical imaging datasets for demonstration.
    
    Creates 4 datasets x 20 images = 80 total sample images.
    """
    
    datasets = {
        'brain_mri': 'Brain MRI',
        'lung_ct': 'Lung CT', 
        'chest_xray': 'Chest X-ray',
        'dermoscopy': 'Dermoscopy'
    }
    
    os.makedirs(sample_dir, exist_ok=True)
    
    for dataset_folder, dataset_name in datasets.items():
        dataset_path = os.path.join(sample_dir, dataset_folder)
        os.makedirs(dataset_path, exist_ok=True)
        
        logger.info(f"Generating {n_images_per_dataset} synthetic {dataset_name} images...")
        
        for i in tqdm(range(n_images_per_dataset), desc=dataset_folder):
            # Generate pattern
            img = generate_medical_pattern(img_size, dataset_folder)
            
            # Convert to uint8 for PNG saving
            img_uint8 = (img * 255).astype(np.uint8)
            
            # Save PNG
            filename = f'sample_{i:03d}.png'
            filepath = os.path.join(dataset_path, filename)
            cv2.imwrite(filepath, img_uint8)
        
        logger.info(f"✓ Generated {n_images_per_dataset} synthetic {dataset_name} images in {dataset_path}")
    
    logger.info(f"\n✅ Sample dataset ready: {sample_dir}/{{brain_mri,lung_ct,chest_xray,dermoscopy}}/")
    logger.info("Run: python data_preparation/prepare_dataset.py to process samples")

if __name__ == "__main__":
    generate_sample_dataset()

