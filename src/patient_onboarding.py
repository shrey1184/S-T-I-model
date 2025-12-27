"""
Patient Onboarding and Personalization System
Collects samples from new patients and fine-tunes model
"""

import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
import json
import numpy as np
from datetime import datetime
from tqdm import tqdm

from models.classifiers import create_model
from src.audio_preprocessing import AudioPreprocessor
from src.dataset import PatientSpecificDataset

class PatientOnboarding:
    def __init__(self, 
                 base_model_path,
                 intents,
                 samples_per_intent=5,
                 device='cuda'):
        """
        Initialize patient onboarding system
        
        Args:
            base_model_path: Path to pre-trained base model
            intents: List of intent names
            samples_per_intent: Number of samples to collect per intent
            device: Device to use
        """
        self.device = device
        self.intents = intents
        self.samples_per_intent = samples_per_intent
        
        # Load base model
        self.base_model, _ = create_model(
            model_type='baseline',
            num_intents=len(intents),
            device=device
        )
        checkpoint = torch.load(base_model_path, map_location=device)
        self.base_model.load_state_dict(checkpoint['model_state_dict'])
        
        # Preprocessor
        self.preprocessor = AudioPreprocessor()
        
        # Patient data
        self.patient_id = None
        self.patient_samples = []
        self.patient_profile = {}
        
    def collect_samples(self, patient_id, audio_files_by_intent):
        """
        Collect samples from a new patient
        
        Args:
            patient_id: Unique patient identifier
            audio_files_by_intent: Dict mapping intent -> list of audio file paths
                Example: {
                    'yes': ['yes1.wav', 'yes2.wav', ...],
                    'no': ['no1.wav', 'no2.wav', ...],
                    ...
                }
        """
        self.patient_id = patient_id
        self.patient_samples = []
        
        print(f"\n{'='*60}")
        print(f"Collecting samples for patient: {patient_id}")
        print(f"{'='*60}\n")
        
        # Validate we have samples for all intents
        missing_intents = set(self.intents) - set(audio_files_by_intent.keys())
        if missing_intents:
            raise ValueError(f"Missing samples for intents: {missing_intents}")
        
        # Process each intent
        for intent in self.intents:
            files = audio_files_by_intent[intent]
            
            if len(files) < self.samples_per_intent:
                print(f"⚠️  Warning: Only {len(files)} samples for '{intent}' "
                      f"(recommended: {self.samples_per_intent})")
            
            print(f"Processing '{intent}' samples: {len(files)} files")
            
            for audio_path in files:
                self.patient_samples.append({
                    'audio_path': audio_path,
                    'intent': intent
                })
        
        print(f"\n✓ Collected {len(self.patient_samples)} total samples")
        
        # Create patient profile
        self.create_patient_profile()
    
    def create_patient_profile(self):
        """Analyze patient samples to create acoustic profile"""
        print("\nAnalyzing patient acoustic characteristics...")
        
        all_features = []
        
        for sample in tqdm(self.patient_samples):
            features = self.preprocessor.preprocess(sample['audio_path'])
            all_features.append({
                'prosodic': features['prosodic'],
                'temporal': features['temporal'],
                'intent': sample['intent']
            })
        
        # Aggregate statistics per intent
        intent_profiles = {}
        
        for intent in self.intents:
            intent_features = [f for f in all_features if f['intent'] == intent]
            
            # Average prosodic features
            prosodic_means = {}
            for key in intent_features[0]['prosodic'].keys():
                values = [f['prosodic'][key] for f in intent_features]
                prosodic_means[key] = float(np.nanmean(values))
            
            # Average temporal features
            temporal_means = {}
            for key in intent_features[0]['temporal'].keys():
                values = [f['temporal'][key] for f in intent_features]
                temporal_means[key] = float(np.mean(values))
            
            intent_profiles[intent] = {
                'prosodic': prosodic_means,
                'temporal': temporal_means,
                'num_samples': len(intent_features)
            }
        
        self.patient_profile = {
            'patient_id': self.patient_id,
            'timestamp': datetime.now().isoformat(),
            'num_intents': len(self.intents),
            'total_samples': len(self.patient_samples),
            'intent_profiles': intent_profiles
        }
        
        print("✓ Patient profile created")
    
    def fine_tune(self, 
                  num_epochs=20,
                  learning_rate=1e-5,
                  save_dir='patient_models'):
        """
        Fine-tune base model on patient-specific data
        
        Args:
            num_epochs: Number of fine-tuning epochs
            learning_rate: Learning rate (should be small)
            save_dir: Directory to save patient-specific model
        """
        print(f"\n{'='*60}")
        print(f"Fine-tuning model for patient {self.patient_id}")
        print(f"{'='*60}\n")
        
        # Create patient dataset with augmentation
        patient_dataset = PatientSpecificDataset(
            patient_samples=self.patient_samples,
            base_preprocessor=self.preprocessor,
            augment=True
        )
        
        # Create data loader
        loader = torch.utils.data.DataLoader(
            patient_dataset,
            batch_size=8,
            shuffle=True
        )
        
        # Freeze most of the base model, only train final layers
        for name, param in self.base_model.named_parameters():
            # Only train classifier head
            if 'classifier' in name or 'fc' in name:
                param.requires_grad = True
            else:
                param.requires_grad = False
        
        # Optimizer
        optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, self.base_model.parameters()),
            lr=learning_rate
        )
        
        criterion = nn.CrossEntropyLoss()
        
        # Training loop
        self.base_model.train()
        
        for epoch in range(num_epochs):
            total_loss = 0
            correct = 0
            total = 0
            
            for batch in loader:
                features = batch['features'].to(self.device)
                labels = batch['label'].to(self.device)
                
                optimizer.zero_grad()
                
                logits, _ = self.base_model(features)
                loss = criterion(logits, labels)
                
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                _, predicted = torch.max(logits, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
            
            epoch_loss = total_loss / len(loader)
            epoch_acc = 100 * correct / total
            
            if (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch+1}/{num_epochs} - "
                      f"Loss: {epoch_loss:.4f}, Acc: {epoch_acc:.2f}%")
        
        # Save patient-specific model
        save_path = Path(save_dir) / f"{self.patient_id}"
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save model
        model_path = save_path / 'model.pt'
        torch.save({
            'model_state_dict': self.base_model.state_dict(),
            'patient_profile': self.patient_profile,
            'intents': self.intents
        }, model_path)
        
        # Save profile separately
        profile_path = save_path / 'profile.json'
        with open(profile_path, 'w') as f:
            json.dump(self.patient_profile, f, indent=2)
        
        print(f"\n✓ Patient-specific model saved to {save_path}")
        
        return model_path
    
    def test_baseline_vs_finetuned(self, test_samples):
        """
        Compare performance before and after fine-tuning
        
        Args:
            test_samples: List of dicts with 'audio_path' and 'intent'
        """
        print("\n" + "="*60)
        print("BASELINE vs FINE-TUNED COMPARISON")
        print("="*60 + "\n")
        
        # Load original base model for comparison
        base_model_original, _ = create_model(
            model_type='baseline',
            num_intents=len(self.intents),
            device=self.device
        )
        
        self.base_model.eval()
        base_model_original.eval()
        
        baseline_correct = 0
        finetuned_correct = 0
        total = len(test_samples)
        
        with torch.no_grad():
            for sample in test_samples:
                # Preprocess
                features = self.preprocessor.preprocess(sample['audio_path'])
                features_tensor = torch.FloatTensor(features['mfcc']).unsqueeze(0).to(self.device)
                
                # True label
                true_intent = sample['intent']
                true_idx = self.intents.index(true_intent)
                
                # Baseline prediction
                logits_base, _ = base_model_original(features_tensor)
                pred_base = torch.argmax(logits_base, dim=1).item()
                
                # Fine-tuned prediction
                logits_ft, _ = self.base_model(features_tensor)
                pred_ft = torch.argmax(logits_ft, dim=1).item()
                
                if pred_base == true_idx:
                    baseline_correct += 1
                if pred_ft == true_idx:
                    finetuned_correct += 1
        
        baseline_acc = 100 * baseline_correct / total
        finetuned_acc = 100 * finetuned_correct / total
        
        print(f"Baseline Accuracy: {baseline_acc:.2f}%")
        print(f"Fine-tuned Accuracy: {finetuned_acc:.2f}%")
        print(f"Improvement: {finetuned_acc - baseline_acc:+.2f}%")


def interactive_collection_guide():
    """
    Interactive guide for collecting patient samples
    Use this during actual patient onboarding
    """
    print("\n" + "="*60)
    print("PATIENT ONBOARDING - SAMPLE COLLECTION GUIDE")
    print("="*60 + "\n")
    
    intents = ['yes', 'no', 'water', 'help', 'pain', 'bathroom']
    samples_per_intent = 5
    
    instructions = """
Instructions for Caregiver:
1. Ensure patient is comfortable and in a quiet environment
2. Test recording equipment before starting
3. For each intent, we will record {samples_per_intent} examples
4. Give patient time to rest between recordings
5. Be patient and encouraging!

For each recording:
- Show patient a visual cue (picture/word)
- Press RECORD
- Patient attempts to say the intent
- Press STOP after 2-3 seconds
- Playback to verify audio quality
- If unclear, re-record

Ready to begin? Press Enter to start...
    """.format(samples_per_intent=samples_per_intent)
    
    print(instructions)
    input()
    
    collected_files = {intent: [] for intent in intents}
    
    for intent in intents:
        print(f"\n{'='*60}")
        print(f"COLLECTING: '{intent.upper()}'")
        print(f"{'='*60}")
        print(f"\nShow patient visual cue for: {intent}")
        print(f"Recording {samples_per_intent} examples...\n")
        
        for i in range(samples_per_intent):
            print(f"Sample {i+1}/{samples_per_intent}")
            print("  1. Press RECORD on your device")
            print("  2. Patient says the intent")
            print("  3. Press STOP")
            
            filename = input(f"  Enter saved filename: ")
            collected_files[intent].append(filename)
            
            print("  ✓ Sample recorded\n")
            
            if i < samples_per_intent - 1:
                input("  Press Enter when ready for next sample...")
    
    print("\n" + "="*60)
    print("COLLECTION COMPLETE!")
    print("="*60)
    print(f"\nTotal samples collected: {sum(len(files) for files in collected_files.values())}")
    
    # Save collection manifest
    manifest_path = 'collected_samples_manifest.json'
    with open(manifest_path, 'w') as f:
        json.dump(collected_files, f, indent=2)
    
    print(f"\n✓ Manifest saved to: {manifest_path}")
    print("\nNext step: Run fine-tuning with these samples")
    
    return collected_files


# Example usage
if __name__ == "__main__":
    # Interactive collection
    # collected_files = interactive_collection_guide()
    
    # Or use pre-collected samples
    intents = ['yes', 'no', 'water', 'help']
    
    audio_files = {
        'yes': ['patient1_yes_1.wav', 'patient1_yes_2.wav', 'patient1_yes_3.wav'],
        'no': ['patient1_no_1.wav', 'patient1_no_2.wav', 'patient1_no_3.wav'],
        'water': ['patient1_water_1.wav', 'patient1_water_2.wav', 'patient1_water_3.wav'],
        'help': ['patient1_help_1.wav', 'patient1_help_2.wav', 'patient1_help_3.wav']
    }
    
    # Initialize onboarding
    onboarding = PatientOnboarding(
        base_model_path='checkpoints/best_model.pt',
        intents=intents,
        samples_per_intent=3
    )
    
    # Collect and analyze
    onboarding.collect_samples('patient_001', audio_files)
    
    # Fine-tune
    model_path = onboarding.fine_tune(num_epochs=20)
    
    print(f"\n✓ Patient model ready at: {model_path}")
