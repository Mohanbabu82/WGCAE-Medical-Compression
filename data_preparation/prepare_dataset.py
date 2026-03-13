import os
import cv2
import numpy as np
from tqdm import tqdm
import logging
# import nibabel as nib
# import pydicom
from PIL import Image

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_nii_image(file_path):
    """Load NIfTI (.nii) medical image"""
    try:
        nii_img = nib.load(file_path)
        img_data = nii_img.get_fdata()
        # Take middle slice if 3D
        if len(img_data.shape) == 3:
            img_data = img_data[:, :, img_data.shape[2]//2]
        return img_data.astype(np.float32)
    except Exception as e:
        logger.warning(f"Failed to load NIfTI {file_path}: {e}")
        return None

def load_dicom_image(file_path):
    """Load DICOM (.dcm) medical image"""
    try:
        ds = pydicom.dcmread(file_path)
        img = ds.pixel_array.astype(np.float32)
        # Normalize by rescale slope/intercept if present
        if 'RescaleSlope' in ds and 'RescaleIntercept' in ds:
            img = img * ds.RescaleSlope + ds.RescaleIntercept
        return img
    except Exception as e:
        logger.warning(f"Failed to load DICOM {file_path}: {e}")
        return None

def process_image(img, img_size=(256, 256)):
    """Convert, resize, normalize image"""
    # Convert to grayscale if multichannel
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    
    # Resize
    img_resized = cv2.resize(img, img_size)
    
    # Normalize to [0,1]
    img_min, img_max = np.min(img_resized), np.max(img_resized)
    if img_max > img_min:
        img_normalized = (img_resized - img_min) / (img_max - img_min)
    else:
        img_normalized = img_resized.astype(np.float32) * 0
    
    return img_normalized

def prepare_medical_dataset(raw_dir='dataset/sample_data', processed_dir='dataset/processed', img_size=(256, 256)):
    """
    Prepare multiple medical imaging datasets for WG-CAE training.
    
    Expects structure:
    dataset/raw/
    ├── BrainWeb_MRI/
    ├── ADNI_MRI/
    ├── UK_Biobank_MRI/
    └── etc/
    
    Supported formats: .png, .jpg, .jpeg, .nii, .dcm
    
    Args:
        raw_dir: Directory containing dataset subfolders
        processed_dir: Directory to save processed dataset
        img_size: Target image size (height, width)
    """
    
    # Create directories
    os.makedirs(processed_dir, exist_ok=True)
    
    # Check if processed dataset already exists
    processed_path = os.path.join(processed_dir, 'medical_dataset.npy')
    if os.path.exists(processed_path):
        logger.info(f"Processed dataset already exists: {processed_path}")
        return processed_path
    
    # Supported extensions (skip NII/DICOM for synthetic data)
    image_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif'}
    
    all_images = []
    dataset_stats = {}
    
    # Find dataset subdirectories (immediate children of raw_dir)
    dataset_dirs = [d for d in os.listdir(raw_dir) if os.path.isdir(os.path.join(raw_dir, d))]
    
    logger.info(f"Found {len(dataset_dirs)} dataset directories: {dataset_dirs}")
    
    for dataset_name in dataset_dirs:
        dataset_path = os.path.join(raw_dir, dataset_name)
        dataset_images = []
        
        logger.info(f"\n=== Processing {dataset_name} ===")
        
        # Walk through dataset directory recursively
        for root, dirs, files in os.walk(dataset_path):
            for file in files:
                if any(file.lower().endswith(ext) for ext in image_extensions):
                    file_path = os.path.join(root, file)
                    
                    try:
                        img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
                        if img is None:
                            img = np.array(Image.open(file_path).convert('L'))
                        
                        if img is None:
                            continue
                        
                        processed_img = process_image(img, img_size)
                        dataset_images.append(processed_img)
                    except Exception as e:
                        logger.warning(f"Error processing {file_path}: {str(e)}")
        
        if dataset_images:
            dataset_stats[dataset_name] = len(dataset_images)
            all_images.extend(dataset_images)
            logger.info(f"{dataset_name}: {len(dataset_images)} images processed")
        else:
            logger.warning(f"No valid images found in {dataset_name}")
    
    if all_images:
        # Stack all images from all datasets
        logger.info(f"\n=== Final Dataset Summary ===")
        for name, count in dataset_stats.items():
            logger.info(f"  {name}: {count} images")
        
        logger.info(f"Total images: {len(all_images)}")
        
        dataset_array = np.stack(all_images, axis=0)
        
        # Save combined dataset
        output_path = os.path.join(processed_dir, 'medical_dataset.npy')
        np.save(output_path, dataset_array)
        
        # Save dataset statistics
        stats_path = os.path.join(processed_dir, 'dataset_stats.json')
        import json
        with open(stats_path, 'w') as f:
            json.dump(dataset_stats, f, indent=2)
        
        logger.info(f"Saved combined dataset: {output_path} (shape: {dataset_array.shape})")
        logger.info(f"Dataset statistics: {stats_path}")
        
        return output_path
    else:
        logger.error("No valid images processed from any dataset")
        return None

if __name__ == "__main__":
    prepare_medical_dataset()

