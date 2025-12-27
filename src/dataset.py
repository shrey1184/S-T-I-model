"""
PyTorch Dataset for Speech-to-Intent Classification
Handles loading, preprocessing, and batching of dysarthric speech data
"""

import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from pathlib import Path
from src.audio_preprocessing import AudioPreprocessor

class SpeechIntentDataset(Dataset):
    def __init__(self, 
                 annotations_file,
                 audio_dir,
                 preprocessor=None,
                 mode='mfcc',
                 cache_features=True):
        """
        Dataset for speech-to-intent classification
        
        Args:
            annotations_file: CSV with columns [audio_path, intent, speaker]
            audio_dir: Directory containing audio files
            preprocessor: AudioPreprocessor instance
            mode: Feature type to use ('mfcc', 'mel', 'raw', 'multimodal')
            cache_features: Whether to cache preprocessed features
        """
        self.annotations = pd.read_csv(annotations_file)
        self.audio_dir = Path(audio_dir)
        self.preprocessor = preprocessor or AudioPreprocessor()
        self.mode = mode
        self.cache_features = cache_features
        self.feature_cache = {}
        
        # Build intent to index mapping
        self.intent_to_idx = {
            intent: idx 
            for idx, intent in enumerate(sorted(self.annotations['intent'].unique()))
        }
        self.idx_to_intent = {v: k for k, v in self.intent_to_idx.items()}
        
    def __len__(self):
        return len(self.annotations)
    
    def __getitem__(self, idx):
        """Get a single training example"""
        try:
            row = self.annotations.iloc[idx]
            audio_path = self.audio_dir / row['audio_path']
            intent_label = self.intent_to_idx[row['intent']]
            speaker_id = row.get('speaker', 'unknown')
            
            # Check cache
            cache_key = f"{idx}_{self.mode}"
            if self.cache_features and cache_key in self.feature_cache:
                features = self.feature_cache[cache_key]
            else:
                # Preprocess audio
                preprocessed = self.preprocessor.preprocess(str(audio_path))
                
                # Select features based on mode
                if self.mode == 'mfcc':
                    features = preprocessed['mfcc']
                elif self.mode == 'mel':
                    features = preprocessed['mel_spectrogram']
                elif self.mode == 'raw':
                    features = preprocessed['audio']
                elif self.mode == 'multimodal':
                    # Combine multiple feature types
                    features = {
                        'mfcc': preprocessed['mfcc'],
                        'mel': preprocessed['mel_spectrogram'],
                        'prosodic': self._prosodic_to_vector(preprocessed['prosodic']),
                        'temporal': self._temporal_to_vector(preprocessed['temporal'])
                    }
                
                # Cache if enabled
                if self.cache_features:
                    self.feature_cache[cache_key] = features
        
            # Convert to tensor
            if self.mode == 'multimodal':
                features_tensor = {
                    k: torch.FloatTensor(v) for k, v in features.items()
                }
            else:
                features_tensor = torch.FloatTensor(features)
            
            return {
                'features': features_tensor,
                'label': torch.tensor(intent_label, dtype=torch.long),
                'speaker_id': speaker_id,
                'filename': row['audio_path']
            }
        except Exception as e:
            # If audio file is corrupted, skip to next valid file
            print(f"Warning: Skipping corrupted file at index {idx}: {e}")
            # Return next item
            return self.__getitem__((idx + 1) % len(self))
    
    def _prosodic_to_vector(self, prosodic_dict):
        """Convert prosodic features dict to vector"""
        return np.array([
            prosodic_dict.get('pitch_mean', 0),
            prosodic_dict.get('pitch_std', 0),
            prosodic_dict.get('pitch_range', 0),
            prosodic_dict.get('energy_mean', 0),
            prosodic_dict.get('energy_std', 0),
            prosodic_dict.get('zcr_mean', 0),
            prosodic_dict.get('voiced_ratio', 0)
        ])
    
    def _temporal_to_vector(self, temporal_dict):
        """Convert temporal features dict to vector"""
        return np.array([
            temporal_dict.get('duration', 0),
            temporal_dict.get('num_onsets', 0),
            temporal_dict.get('onset_rate', 0)
        ])
    
    def get_class_weights(self):
        """Calculate class weights for imbalanced datasets"""
        label_counts = self.annotations['intent'].value_counts()
        total = len(self.annotations)
        weights = {
            self.intent_to_idx[intent]: total / (len(label_counts) * count)
            for intent, count in label_counts.items()
        }
        return torch.FloatTensor([weights[i] for i in range(len(weights))])


class PatientSpecificDataset(Dataset):
    """Dataset for fine-tuning on patient-specific data"""
    
    def __init__(self, 
                 patient_samples,
                 base_preprocessor,
                 augment=True):
        """
        Args:
            patient_samples: List of dicts with 'audio_path' and 'intent'
            base_preprocessor: Trained AudioPreprocessor
            augment: Whether to apply data augmentation
        """
        self.samples = patient_samples
        self.preprocessor = base_preprocessor
        self.augment = augment
        
        # Build patient-specific intent mapping
        intents = sorted(set(s['intent'] for s in patient_samples))
        self.intent_to_idx = {intent: idx for idx, intent in enumerate(intents)}
        
    def __len__(self):
        # If augmenting, each sample generates multiple versions
        multiplier = 5 if self.augment else 1
        return len(self.samples) * multiplier
    
    def __getitem__(self, idx):
        # Get base sample
        base_idx = idx // 5 if self.augment else idx
        sample = self.samples[base_idx]
        
        # Preprocess
        features = self.preprocessor.preprocess(sample['audio_path'])
        
        # Apply augmentation if enabled
        if self.augment:
            aug_idx = idx % 5
            features = self._augment(features, aug_idx)
        
        return {
            'features': torch.FloatTensor(features['mfcc']),
            'label': torch.tensor(
                self.intent_to_idx[sample['intent']], 
                dtype=torch.long
            )
        }
    
    def _augment(self, features, aug_type):
        """Apply data augmentation"""
        audio = features['audio']
        
        if aug_type == 0:
            # Time stretch
            audio = self._time_stretch(audio, rate=np.random.uniform(0.9, 1.1))
        elif aug_type == 1:
            # Pitch shift
            audio = self._pitch_shift(audio, steps=np.random.randint(-2, 3))
        elif aug_type == 2:
            # Add noise
            noise = np.random.normal(0, 0.005, len(audio))
            audio = audio + noise
        elif aug_type == 3:
            # Volume adjustment
            audio = audio * np.random.uniform(0.8, 1.2)
        # aug_type == 4: no augmentation
        
        # Re-extract features from augmented audio
        features['audio'] = audio
        features['mfcc'] = self.preprocessor.extract_mfcc(audio)
        
        return features
    
    def _time_stretch(self, audio, rate):
        """Stretch/compress audio in time"""
        import librosa
        return librosa.effects.time_stretch(audio, rate=rate)
    
    def _pitch_shift(self, audio, steps):
        """Shift pitch up or down"""
        import librosa
        return librosa.effects.pitch_shift(
            audio, 
            sr=self.preprocessor.sample_rate, 
            n_steps=steps
        )


def create_data_loaders(annotations_file,
                       audio_dir,
                       batch_size=32,
                       train_split=0.8,
                       mode='mfcc'):
    """
    Create train and validation data loaders
    
    Returns:
        train_loader, val_loader, dataset (for accessing label mappings)
    """
    # Load full dataset
    dataset = SpeechIntentDataset(
        annotations_file=annotations_file,
        audio_dir=audio_dir,
        mode=mode,
        cache_features=True
    )
    
    # Split into train/val
    total_size = len(dataset)
    train_size = int(train_split * total_size)
    val_size = total_size - train_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Create loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    return train_loader, val_loader, dataset


# Example usage
if __name__ == "__main__":
    # Create data loaders
    train_loader, val_loader, dataset = create_data_loaders(
        annotations_file="data/annotations.csv",
        audio_dir="data/audio",
        batch_size=16,
        mode='mfcc'
    )
    
    print(f"Number of intents: {len(dataset.intent_to_idx)}")
    print(f"Intent mapping: {dataset.intent_to_idx}")
    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    
    # Test single batch
    batch = next(iter(train_loader))
    print(f"\nBatch shapes:")
    print(f"Features: {batch['features'].shape}")
    print(f"Labels: {batch['label'].shape}")
