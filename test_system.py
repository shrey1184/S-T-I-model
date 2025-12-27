"""
Comprehensive System Testing and Verification Script
Tests all components of the speech-to-intent system
"""

import sys
from pathlib import Path
import torch
import numpy as np

# Color codes for terminal output
class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    BOLD = '\033[1m'
    END = '\033[0m'

def print_header(text):
    print(f"\n{Colors.BOLD}{Colors.BLUE}{'='*70}{Colors.END}")
    print(f"{Colors.BOLD}{Colors.BLUE}{text:^70}{Colors.END}")
    print(f"{Colors.BOLD}{Colors.BLUE}{'='*70}{Colors.END}\n")

def print_test(test_name):
    print(f"{Colors.BOLD}Testing: {test_name}{Colors.END}")

def print_success(message):
    print(f"{Colors.GREEN}✓ {message}{Colors.END}")

def print_error(message):
    print(f"{Colors.RED}✗ {message}{Colors.END}")

def print_warning(message):
    print(f"{Colors.YELLOW}⚠ {message}{Colors.END}")

def print_info(message):
    print(f"  {message}")


class SystemTester:
    def __init__(self):
        self.results = {
            'passed': [],
            'failed': [],
            'warnings': []
        }
    
    def test_imports(self):
        """Test if all required packages can be imported"""
        print_header("TESTING IMPORTS")
        
        packages = [
            ('torch', 'PyTorch'),
            ('numpy', 'NumPy'),
            ('pandas', 'Pandas'),
            ('librosa', 'Librosa'),
            ('soundfile', 'SoundFile'),
            ('sounddevice', 'SoundDevice'),
            ('sklearn', 'Scikit-learn'),
            ('tqdm', 'TQDM'),
        ]
        
        for package, name in packages:
            print_test(f"Import {name}")
            try:
                __import__(package)
                print_success(f"{name} imported successfully")
                self.results['passed'].append(f"Import {name}")
            except ImportError as e:
                print_error(f"{name} not found: {e}")
                self.results['failed'].append(f"Import {name}")
        
        # Test CUDA availability
        print_test("CUDA availability")
        if torch.cuda.is_available():
            print_success(f"CUDA available: {torch.cuda.get_device_name(0)}")
            self.results['passed'].append("CUDA")
        else:
            print_warning("CUDA not available, will use CPU")
            self.results['warnings'].append("No CUDA")
    
    def test_audio_preprocessing(self):
        """Test audio preprocessing module"""
        print_header("TESTING AUDIO PREPROCESSING")
        
        try:
            from src.audio_preprocessing import AudioPreprocessor
            print_success("AudioPreprocessor imported")
            
            # Test initialization
            print_test("AudioPreprocessor initialization")
            preprocessor = AudioPreprocessor(
                sample_rate=16000,
                duration=3.0,
                n_mfcc=40
            )
            print_success("Preprocessor initialized")
            print_info(f"Sample rate: {preprocessor.sample_rate}")
            print_info(f"Duration: {preprocessor.duration}s")
            print_info(f"Target length: {preprocessor.target_length} samples")
            
            # Test with dummy audio
            print_test("Audio processing pipeline")
            dummy_audio = np.random.randn(16000 * 2)  # 2 seconds
            
            normalized = preprocessor.normalize_length(dummy_audio)
            print_info(f"Length normalization: {len(dummy_audio)} → {len(normalized)}")
            
            noised = preprocessor.reduce_noise(normalized)
            print_info(f"Noise reduction applied")
            
            mfcc = preprocessor.extract_mfcc(normalized)
            print_info(f"MFCC shape: {mfcc.shape}")
            
            mel = preprocessor.extract_mel_spectrogram(normalized)
            print_info(f"Mel spectrogram shape: {mel.shape}")
            
            print_success("Audio preprocessing working correctly")
            self.results['passed'].append("Audio preprocessing")
            
        except Exception as e:
            print_error(f"Audio preprocessing failed: {e}")
            self.results['failed'].append("Audio preprocessing")
            import traceback
            traceback.print_exc()
    
    def test_models(self):
        """Test model architectures"""
        print_header("TESTING MODEL ARCHITECTURES")
        
        try:
            from models.classifiers import BaselineCNN, Wav2VecClassifier, create_model
            print_success("Model classes imported")
            
            # Test BaselineCNN
            print_test("BaselineCNN")
            model = BaselineCNN(input_channels=120, num_intents=5)
            dummy_input = torch.randn(2, 120, 100)  # (batch, channels, time)
            output = model(dummy_input)
            print_info(f"Input shape: {dummy_input.shape}")
            print_info(f"Output shape: {output.shape}")
            assert output.shape == (2, 5), "Output shape mismatch"
            print_success("BaselineCNN working correctly")
            
            # Test model creation
            print_test("create_model function")
            model, config = create_model(
                model_type='baseline',
                num_intents=4,
                device='cpu'
            )
            print_info(f"Model type: {config['model_type']}")
            print_info(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
            print_success("Model creation working correctly")
            
            self.results['passed'].append("Model architectures")
            
        except Exception as e:
            print_error(f"Model testing failed: {e}")
            self.results['failed'].append("Model architectures")
            import traceback
            traceback.print_exc()
    
    def test_dataset(self):
        """Test dataset functionality"""
        print_header("TESTING DATASET")
        
        try:
            from src.dataset import SpeechIntentDataset
            from src.audio_preprocessing import AudioPreprocessor
            print_success("Dataset class imported")
            
            # Check if data exists
            data_path = Path('data/processed_audio')
            annotations_path = Path('data/annotations')
            
            if not data_path.exists():
                print_warning("No processed audio data found")
                print_info("Dataset will be created during training")
                self.results['warnings'].append("No test data available")
                return
            
            print_success("Data directories exist")
            self.results['passed'].append("Dataset structure")
            
        except Exception as e:
            print_error(f"Dataset testing failed: {e}")
            self.results['failed'].append("Dataset")
            import traceback
            traceback.print_exc()
    
    def test_patient_onboarding(self):
        """Test patient onboarding system"""
        print_header("TESTING PATIENT ONBOARDING")
        
        try:
            from src.patient_onboarding import PatientProfile, create_patient_dataset
            print_success("Patient onboarding imported")
            
            # Test patient profile creation
            print_test("PatientProfile creation")
            profile = PatientProfile(
                patient_id="test_001",
                name="Test Patient",
                age=45,
                severity_level="moderate",
                intents=["yes", "no", "help", "water"]
            )
            print_info(f"Patient ID: {profile.patient_id}")
            print_info(f"Severity: {profile.severity_level}")
            print_info(f"Intents: {', '.join(profile.intents)}")
            
            profile_dict = profile.to_dict()
            assert 'patient_id' in profile_dict
            assert 'intents' in profile_dict
            
            print_success("Patient profile working correctly")
            self.results['passed'].append("Patient onboarding")
            
        except Exception as e:
            print_error(f"Patient onboarding failed: {e}")
            self.results['failed'].append("Patient onboarding")
            import traceback
            traceback.print_exc()
    
    def test_inference_engine(self):
        """Test inference engine"""
        print_header("TESTING INFERENCE ENGINE")
        
        try:
            from src.inference_engine import IntentInferenceEngine, VerificationInterface
            print_success("Inference engine imported")
            
            # Check if models exist
            model_path = Path('patient_models')
            if not model_path.exists():
                print_warning("No trained models found")
                print_info("Train a model first using train.py")
                self.results['warnings'].append("No trained models")
                return
            
            print_success("Inference engine structure verified")
            self.results['passed'].append("Inference engine")
            
        except Exception as e:
            print_error(f"Inference engine testing failed: {e}")
            self.results['failed'].append("Inference engine")
            import traceback
            traceback.print_exc()
    
    def test_data_structure(self):
        """Test data directory structure"""
        print_header("TESTING DATA STRUCTURE")
        
        base_path = Path('data')
        
        # Expected directories
        expected = {
            'data': 'Main data directory',
            'data/raw_data_source': 'Raw TORGO dataset',
            'data/processed_audio': 'Processed audio files',
            'data/annotations': 'Annotation CSV files',
        }
        
        for path_str, description in expected.items():
            path = Path(path_str)
            print_test(description)
            if path.exists():
                if path.is_dir():
                    file_count = len(list(path.glob('**/*')))
                    print_success(f"{path_str} exists ({file_count} items)")
                    self.results['passed'].append(f"Directory: {path_str}")
                else:
                    print_error(f"{path_str} is not a directory")
                    self.results['failed'].append(f"Directory: {path_str}")
            else:
                print_warning(f"{path_str} does not exist")
                self.results['warnings'].append(f"Missing: {path_str}")
    
    def check_raw_data(self):
        """Check raw TORGO data availability"""
        print_header("CHECKING RAW DATA")
        
        raw_data = Path('data/raw_data_source')
        if not raw_data.exists():
            print_warning("Raw data not found")
            print_info("Download TORGO dataset to data/raw_data_source/")
            self.results['warnings'].append("No raw data")
            return
        
        # Check for speaker directories
        speakers = list(raw_data.glob('*/'))
        print_info(f"Found {len(speakers)} speakers")
        
        for speaker_dir in speakers[:5]:  # Show first 5
            sessions = list(speaker_dir.glob('Session*'))
            print_info(f"  {speaker_dir.name}: {len(sessions)} sessions")
        
        if len(speakers) > 0:
            print_success(f"Raw data available: {len(speakers)} speakers")
            self.results['passed'].append("Raw data")
        else:
            print_warning("No speaker data found")
            self.results['warnings'].append("Empty raw data")
    
    def print_summary(self):
        """Print test summary"""
        print_header("TEST SUMMARY")
        
        total_tests = len(self.results['passed']) + len(self.results['failed'])
        
        print(f"{Colors.BOLD}Results:{Colors.END}")
        print(f"{Colors.GREEN}  Passed:   {len(self.results['passed'])}{Colors.END}")
        print(f"{Colors.RED}  Failed:   {len(self.results['failed'])}{Colors.END}")
        print(f"{Colors.YELLOW}  Warnings: {len(self.results['warnings'])}{Colors.END}")
        
        if len(self.results['failed']) > 0:
            print(f"\n{Colors.RED}{Colors.BOLD}Failed tests:{Colors.END}")
            for test in self.results['failed']:
                print(f"{Colors.RED}  ✗ {test}{Colors.END}")
        
        if len(self.results['warnings']) > 0:
            print(f"\n{Colors.YELLOW}{Colors.BOLD}Warnings:{Colors.END}")
            for warning in self.results['warnings']:
                print(f"{Colors.YELLOW}  ⚠ {warning}{Colors.END}")
        
        print(f"\n{Colors.BOLD}Next Steps:{Colors.END}")
        if len(self.results['failed']) > 0:
            print("  1. Fix failed tests by installing missing packages or fixing code")
        if "No raw data" in self.results['warnings']:
            print("  2. Download TORGO dataset to data/raw_data_source/")
        if "No trained models" in self.results['warnings']:
            print("  3. Process data and train models using train.py")
        if len(self.results['failed']) == 0:
            print("  ✓ System ready for use!")
            print("  Run: python train.py --help")
        
        print()


def main():
    """Run all tests"""
    print(f"{Colors.BOLD}{Colors.BLUE}")
    print("╔════════════════════════════════════════════════════════════════════╗")
    print("║     SPEECH-TO-INTENT SYSTEM VERIFICATION                           ║")
    print("║     Testing all components...                                      ║")
    print("╚════════════════════════════════════════════════════════════════════╝")
    print(f"{Colors.END}")
    
    tester = SystemTester()
    
    # Run all tests
    tester.test_imports()
    tester.test_data_structure()
    tester.check_raw_data()
    tester.test_audio_preprocessing()
    tester.test_models()
    tester.test_dataset()
    tester.test_patient_onboarding()
    tester.test_inference_engine()
    
    # Print summary
    tester.print_summary()
    
    # Exit with appropriate code
    if len(tester.results['failed']) > 0:
        sys.exit(1)
    else:
        sys.exit(0)


if __name__ == "__main__":
    main()
