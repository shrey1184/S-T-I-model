"""
Quick System Check - Fast verification of key components
Run this for a quick health check
"""

import sys
from pathlib import Path

def check():
    print("\n🔍 Quick System Check\n")
    
    issues = []
    
    # 1. Check Python files exist
    print("📄 Checking Python files...")
    required_files = [
        'src/audio_preprocessing.py',
        'src/dataset.py',
        'src/patient_onboarding.py',
        'src/inference_engine.py',
        'models/classifiers.py',
        'train.py'
    ]
    
    for file in required_files:
        if Path(file).exists():
            print(f"  ✓ {file}")
        else:
            print(f"  ✗ {file} - MISSING")
            issues.append(f"Missing: {file}")
    
    # 2. Check imports
    print("\n📦 Checking key imports...")
    try:
        import torch
        print(f"  ✓ PyTorch {torch.__version__}")
    except ImportError:
        print(f"  ✗ PyTorch not installed")
        issues.append("Install: pip install torch")
    
    try:
        import librosa
        print(f"  ✓ librosa {librosa.__version__}")
    except ImportError:
        print(f"  ✗ librosa not installed")
        issues.append("Install: pip install librosa")
    
    try:
        import soundfile
        print(f"  ✓ soundfile")
    except ImportError:
        print(f"  ✗ soundfile not installed")
        issues.append("Install: pip install soundfile")
    
    # 3. Check data directories
    print("\n📁 Checking data structure...")
    dirs = ['data', 'data/raw_data_source', 'data/processed_audio', 'data/annotations']
    for d in dirs:
        if Path(d).exists():
            print(f"  ✓ {d}/")
        else:
            print(f"  ⚠ {d}/ - not found")
    
    # 4. Check raw data
    print("\n🗂️  Checking raw data...")
    raw_path = Path('data/raw_data_source')
    if raw_path.exists():
        speakers = list(raw_path.glob('*/'))
        if speakers:
            print(f"  ✓ Found {len(speakers)} speakers")
        else:
            print(f"  ⚠ No speaker data found")
            issues.append("Download TORGO dataset")
    else:
        print(f"  ⚠ Raw data directory not found")
        issues.append("Create data/raw_data_source/ and add TORGO data")
    
    # Summary
    print("\n" + "="*50)
    if not issues:
        print("✅ System looks good!")
        print("\nNext: python test_system.py (full test)")
        print("   or python train.py (start training)")
    else:
        print(f"⚠️  Found {len(issues)} issues:\n")
        for i, issue in enumerate(issues, 1):
            print(f"  {i}. {issue}")
        print("\nFix these issues and run again")
    print("="*50 + "\n")
    
    return len(issues) == 0

if __name__ == "__main__":
    success = check()
    sys.exit(0 if success else 1)
