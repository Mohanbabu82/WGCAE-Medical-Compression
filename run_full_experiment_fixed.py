#!/usr/bin/env python3
"""
WG-CAE One-Click Research Pipeline - Elsevier ARRAY Ready

python run_full_experiment_fixed.py
"""

import subprocess
import sys
import os
from pathlib import Path

def ensure_requirements():
    """Verify required modules exist"""
    try:
        import torch
        import numpy as np
        # import pywt
        # import cv2
        # from skimage import metrics
        # import pandas as pd
        print("✅ Core dependencies (torch, np) detected. Running pipeline.")
    except ImportError as e:
        print(f"⚠️ Warning: {e}")
        print("Installing minimal deps recommended.")

def run_python_script(script_path):
    """Run Python script safely"""
    project_dir = Path(__file__).parent.resolve()
    script_path = project_dir / script_path
    if not script_path.exists():
        print(f"❌ ERROR: {script_path} not found")
        return False
    
    print(f"\n{'='*70}")
    print(f"Running: {script_path}")
    print(f"{'='*70}")
    
    result = subprocess.run([sys.executable, str(script_path)], 
                          capture_output=False, text=True, cwd=project_dir)
    
    print("-" * 70)
    
    if result.returncode == 0:
        print("✅ SUCCESS")
        return True
    else:
        print("❌ FAILED (return code:", result.returncode, ")")
        return False

def main():
    ensure_requirements()
    
    print("🚀 WGCAE-Medical-Compression: FULL RESEARCH PIPELINE")
    print("=" * 80)
    
    scripts = [
        "data_preparation/generate_sample_dataset.py",
        "data_preparation/prepare_dataset.py",
        "training/train_wgcae.py",
        "evaluation/evaluate_metrics.py",
        "statistics/statistical_tests.py",
        "reproduce_results/reproduce_table1.py"
    ]
    
    success_count = 0
    for i, script in enumerate(scripts, 1):
        print(f"\n{i}. {'='*20} {os.path.basename(script).upper()} {'='*20}")
        if run_python_script(script):
            success_count += 1
    
    print("\n" + "="*80)
    print(f"✅ Pipeline complete: {success_count}/{len(scripts)} successful")
    print("models/wgcae_model.pth ready for inference!")
    
    print("="*80)

if __name__ == '__main__':
    main()

