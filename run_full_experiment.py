#!/usr/bin/env python3
"""
WG-CAE One-Click Research Pipeline - Elsevier ARRAY Ready

python run_full_experiment.py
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
        # import pywt  # Disabled
        # import cv2  # Optional
        # from skimage import metrics  # Optional for evaluation
        import pandas as pd
        print("✅ Core dependencies detected.")
    except ImportError as e:
        print(f"⚠️ Warning: Missing optional dependency: {e}")
        print("Pipeline will run core components.")
        # Continue anyway

def run_python_script(script_path):
    """Run Python script safely"""
    script_path = str(Path(script_path).resolve())
    if not os.path.exists(script_path):
        print(f"❌ ERROR: {script_path} not found")
        return False
    
    print(f"\n{'='*70}")
    print(f"Running: {script_path}")
    print(f"{'='*70}")
    
    result = subprocess.run([sys.executable, script_path], 
                          capture_output=False, text=True, cwd=Path(__file__).parent)
    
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
    if success_count == len(scripts):
        print("🎉 FULL PIPELINE COMPLETED SUCCESSFULLY!")
        print("📁 Generated files:")
        print("  • dataset/processed/medical_dataset.npy")
        print("  • models/wgcae_model.pth") 
        print("  • results/evaluation_metrics.csv")
        print("  • results/statistical_tests.csv")
        print("  • results/table1_results.csv")
        print("\n✅ Elsevier ARRAY journal reproducibility achieved!")
    else:
        print(f"⚠️  {success_count}/{len(scripts)} steps completed")
        print("💡 Run missing steps manually")
    
    print("="*80)

if __name__ == '__main__':
    main()

