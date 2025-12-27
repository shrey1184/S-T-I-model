"""
Audio Preprocessing Pipeline for Dysarthric Speech
Handles noise reduction, normalization, and feature extraction
"""

import librosa
import numpy as np
import torch
import torchaudio
from pathlib import Path

class AudioPreprocessor:
    def __init__(self, 
                 sample_rate=16000, 
                 duration=3.0,
                 n_mfcc=40,
                 n_mels=80):
        """
        Initialize audio preprocessor for speech-to-intent
        
        Args:
            sample_rate: Target sample rate (16kHz standard for speech)
            duration: Fixed duration for all clips (seconds)
            n_mfcc: Number of MFCC coefficients
            n_mels: Number of mel filterbanks
        """
        self.sample_rate = sample_rate
        self.duration = duration
        self.target_length = int(sample_rate * duration)
        self.n_mfcc = n_mfcc
        self.n_mels = n_mels
        
    def load_audio(self, filepath):
        """Load audio file and resample to target rate"""
        audio, sr = librosa.load(filepath, sr=self.sample_rate)
        return audio, sr
    
    def normalize_length(self, audio):
        """Pad or trim audio to fixed length"""
        if len(audio) > self.target_length:
            # Trim from center to preserve start and end
            start = (len(audio) - self.target_length) // 2
            audio = audio[start:start + self.target_length]
        elif len(audio) < self.target_length:
            # Pad with zeros
            pad_length = self.target_length - len(audio)
            audio = np.pad(audio, (0, pad_length), mode='constant')
        return audio
    
    def reduce_noise(self, audio):
        """Simple noise reduction using spectral gating"""
        # Estimate noise from quietest 10% of signal
        noise_threshold = np.percentile(np.abs(audio), 10)
        
        # Apply soft gating
        mask = np.abs(audio) > noise_threshold
        audio_cleaned = audio * mask
        
        return audio_cleaned
    
    def normalize_amplitude(self, audio):
        """Normalize audio amplitude to [-1, 1] range"""
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val
        return audio
    
    def extract_mfcc(self, audio):
        """Extract MFCC features"""
        mfcc = librosa.feature.mfcc(
            y=audio, 
            sr=self.sample_rate, 
            n_mfcc=self.n_mfcc
        )
        # Add delta and delta-delta features
        mfcc_delta = librosa.feature.delta(mfcc)
        mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
        
        features = np.concatenate([mfcc, mfcc_delta, mfcc_delta2], axis=0)
        return features
    
    def extract_mel_spectrogram(self, audio):
        """Extract mel spectrogram"""
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_mels=self.n_mels
        )
        # Convert to log scale (dB)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_spec_db
    
    def extract_prosodic_features(self, audio):
        """Extract prosodic features (pitch, energy, rhythm)"""
        # Pitch (F0) contour
        f0, voiced_flag, voiced_probs = librosa.pyin(
            audio,
            fmin=librosa.note_to_hz('C2'),
            fmax=librosa.note_to_hz('C7'),
            sr=self.sample_rate
        )
        
        # Energy envelope
        energy = librosa.feature.rms(y=audio)[0]
        
        # Zero crossing rate (indicates voicing)
        zcr = librosa.feature.zero_crossing_rate(audio)[0]
        
        # Aggregate statistics
        prosodic_features = {
            'pitch_mean': np.nanmean(f0),
            'pitch_std': np.nanstd(f0),
            'pitch_range': np.nanmax(f0) - np.nanmin(f0),
            'energy_mean': np.mean(energy),
            'energy_std': np.std(energy),
            'zcr_mean': np.mean(zcr),
            'voiced_ratio': np.mean(voiced_flag)
        }
        
        return prosodic_features
    
    def extract_temporal_features(self, audio):
        """Extract temporal/rhythm features"""
        # Onset detection
        onset_env = librosa.onset.onset_strength(y=audio, sr=self.sample_rate)
        onset_frames = librosa.onset.onset_detect(
            onset_envelope=onset_env,
            sr=self.sample_rate
        )
        
        temporal_features = {
            'duration': len(audio) / self.sample_rate,
            'num_onsets': len(onset_frames),
            'onset_rate': len(onset_frames) / (len(audio) / self.sample_rate)
        }
        
        return temporal_features
    
    def preprocess(self, filepath):
        """Complete preprocessing pipeline"""
        # Load audio
        audio, sr = self.load_audio(filepath)
        
        # Noise reduction
        audio = self.reduce_noise(audio)
        
        # Normalize amplitude
        audio = self.normalize_amplitude(audio)
        
        # Normalize length
        audio = self.normalize_length(audio)
        
        # Extract features
        mfcc = self.extract_mfcc(audio)
        mel_spec = self.extract_mel_spectrogram(audio)
        prosodic = self.extract_prosodic_features(audio)
        temporal = self.extract_temporal_features(audio)
        
        return {
            'audio': audio,
            'mfcc': mfcc,
            'mel_spectrogram': mel_spec,
            'prosodic': prosodic,
            'temporal': temporal
        }


# Example usage
if __name__ == "__main__":
    preprocessor = AudioPreprocessor(sample_rate=16000, duration=3.0)
    
    # Process single file
    features = preprocessor.preprocess("data/raw_data_source/F01/Session1/wav_headMic/0001.wav")
    
    print("Audio shape:", features['audio'].shape)
    print("MFCC shape:", features['mfcc'].shape)
    print("Mel spectrogram shape:", features['mel_spectrogram'].shape)
    print("Prosodic features:", features['prosodic'])
    print("Temporal features:", features['temporal'])
