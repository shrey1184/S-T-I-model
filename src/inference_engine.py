"""
Real-time Inference System with Verification Loop
Production-ready inference with confidence thresholds and feedback
"""

import torch
import numpy as np
from pathlib import Path
import json
import sounddevice as sd
import soundfile as sf
from datetime import datetime
from collections import deque

import sys
sys.path.append(str(Path(__file__).parent.parent))

from models.classifiers import create_model
from src.audio_preprocessing import AudioPreprocessor


class IntentInferenceEngine:
    def __init__(self,
                 model_path,
                 patient_id,
                 confidence_threshold=0.7,
                 device='cuda'):
        """
        Initialize inference engine
        
        Args:
            model_path: Path to patient-specific model
            patient_id: Patient identifier
            confidence_threshold: Minimum confidence for auto-acceptance
            device: Device to run inference on
        """
        self.device = device
        self.patient_id = patient_id
        self.confidence_threshold = confidence_threshold
        
        # Load model and metadata
        checkpoint = torch.load(model_path, map_location=device)
        self.intents = checkpoint['intents']
        self.patient_profile = checkpoint['patient_profile']
        
        # Initialize model
        self.model, _ = create_model(
            model_type='baseline',
            num_intents=len(self.intents),
            device=device
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        # Preprocessor
        self.preprocessor = AudioPreprocessor()
        
        # Feedback collection for continuous improvement
        self.feedback_buffer = deque(maxlen=100)
        
        # Statistics
        self.stats = {
            'total_predictions': 0,
            'high_confidence': 0,
            'low_confidence': 0,
            'verified_correct': 0,
            'verified_incorrect': 0,
            'per_intent_accuracy': {intent: {'correct': 0, 'total': 0} 
                                   for intent in self.intents}
        }
        
        print(f"✓ Inference engine loaded for patient: {patient_id}")
        print(f"✓ Intents: {', '.join(self.intents)}")
        print(f"✓ Confidence threshold: {confidence_threshold}")
    
    def predict_from_file(self, audio_path, return_probabilities=False):
        """
        Predict intent from audio file
        
        Args:
            audio_path: Path to audio file
            return_probabilities: Whether to return full probability distribution
            
        Returns:
            dict with prediction results
        """
        # Preprocess audio
        features = self.preprocessor.preprocess(audio_path)
        features_tensor = torch.FloatTensor(features['mfcc']).unsqueeze(0).to(self.device)
        
        # Inference
        with torch.no_grad():
            pred_class, confidence, probs = self.model.predict_with_confidence(features_tensor)
        
        # Convert to Python types
        predicted_intent = self.intents[pred_class.item()]
        confidence_score = confidence.item()
        
        # Determine if verification needed
        needs_verification = confidence_score < self.confidence_threshold
        
        result = {
            'predicted_intent': predicted_intent,
            'confidence': confidence_score,
            'needs_verification': needs_verification,
            'timestamp': datetime.now().isoformat()
        }
        
        if return_probabilities:
            result['probabilities'] = {
                intent: float(probs[0, i].item())
                for i, intent in enumerate(self.intents)
            }
        
        # Update stats
        self.stats['total_predictions'] += 1
        if needs_verification:
            self.stats['low_confidence'] += 1
        else:
            self.stats['high_confidence'] += 1
        
        return result
    
    def predict_from_recording(self, 
                               duration=3.0, 
                               sample_rate=16000,
                               return_probabilities=False):
        """
        Record audio and predict intent in real-time
        
        Args:
            duration: Recording duration in seconds
            sample_rate: Audio sample rate
            return_probabilities: Whether to return full probability distribution
            
        Returns:
            dict with prediction results
        """
        print(f"\nRecording for {duration} seconds...")
        print("Speak now!")
        
        # Record audio
        audio = sd.rec(
            int(duration * sample_rate),
            samplerate=sample_rate,
            channels=1,
            dtype='float32'
        )
        sd.wait()
        
        print("✓ Recording complete")
        
        # Save temporary file
        temp_path = Path('temp_recording.wav')
        sf.write(temp_path, audio, sample_rate)
        
        # Predict
        result = self.predict_from_file(temp_path, return_probabilities)
        
        # Clean up
        temp_path.unlink()
        
        return result
    
    def verify_prediction(self, result, actual_intent):
        """
        Verify prediction with ground truth
        
        Args:
            result: Prediction result dict from predict_*
            actual_intent: Actual intent (from caregiver/user verification)
            
        Returns:
            bool indicating if prediction was correct
        """
        predicted = result['predicted_intent']
        is_correct = (predicted == actual_intent)
        
        # Update statistics
        if is_correct:
            self.stats['verified_correct'] += 1
        else:
            self.stats['verified_incorrect'] += 1
        
        # Update per-intent stats
        self.stats['per_intent_accuracy'][actual_intent]['total'] += 1
        if is_correct:
            self.stats['per_intent_accuracy'][actual_intent]['correct'] += 1
        
        # Store feedback for retraining
        feedback = {
            'timestamp': result['timestamp'],
            'predicted': predicted,
            'actual': actual_intent,
            'confidence': result['confidence'],
            'correct': is_correct
        }
        self.feedback_buffer.append(feedback)
        
        return is_correct
    
    def get_accuracy_report(self):
        """Generate accuracy report"""
        total_verified = self.stats['verified_correct'] + self.stats['verified_incorrect']
        
        if total_verified == 0:
            overall_accuracy = 0.0
        else:
            overall_accuracy = 100 * self.stats['verified_correct'] / total_verified
        
        # Per-intent accuracy
        per_intent = {}
        for intent, counts in self.stats['per_intent_accuracy'].items():
            if counts['total'] > 0:
                acc = 100 * counts['correct'] / counts['total']
            else:
                acc = 0.0
            per_intent[intent] = {
                'accuracy': acc,
                'samples': counts['total']
            }
        
        # Confidence breakdown
        high_conf_pct = 0
        if self.stats['total_predictions'] > 0:
            high_conf_pct = 100 * self.stats['high_confidence'] / self.stats['total_predictions']
        
        return {
            'overall_accuracy': overall_accuracy,
            'total_predictions': self.stats['total_predictions'],
            'verified_predictions': total_verified,
            'high_confidence_rate': high_conf_pct,
            'per_intent_accuracy': per_intent
        }
    
    def save_feedback_for_retraining(self, filepath='feedback_data.json'):
        """Save collected feedback for model retraining"""
        feedback_list = list(self.feedback_buffer)
        
        with open(filepath, 'w') as f:
            json.dump({
                'patient_id': self.patient_id,
                'timestamp': datetime.now().isoformat(),
                'feedback': feedback_list,
                'stats': self.stats
            }, f, indent=2)
        
        print(f"✓ Feedback saved to {filepath}")
        return filepath


class VerificationInterface:
    """
    Simple verification interface for caregivers
    Can be adapted to GUI, web interface, or eye-tracking system
    """
    
    def __init__(self, inference_engine):
        self.engine = inference_engine
        self.intents = inference_engine.intents
    
    def show_prediction(self, result):
        """Display prediction to caregiver/patient"""
        print("\n" + "="*60)
        print("PREDICTION")
        print("="*60)
        print(f"\nIntent: {result['predicted_intent'].upper()}")
        print(f"Confidence: {result['confidence']:.1%}")
        
        if result['needs_verification']:
            print("\n⚠️  LOW CONFIDENCE - Verification recommended")
        else:
            print("\n✓ HIGH CONFIDENCE")
        
        if 'probabilities' in result:
            print("\nProbability breakdown:")
            for intent, prob in result['probabilities'].items():
                bar = '█' * int(prob * 40)
                print(f"  {intent:12s}: {prob:.2%} {bar}")
    
    def get_verification(self, result):
        """
        Get verification from caregiver
        
        Returns:
            actual_intent (str) or None if prediction accepted
        """
        self.show_prediction(result)
        
        print("\n" + "-"*60)
        print("VERIFICATION")
        print("-"*60)
        print("\nOptions:")
        print("  1. Accept prediction (press Enter)")
        print("  2. Correct prediction (enter intent number)")
        
        for i, intent in enumerate(self.intents):
            print(f"     {i+1}. {intent}")
        
        choice = input("\nYour choice: ").strip()
        
        if choice == "":
            # Accept prediction
            return result['predicted_intent']
        else:
            try:
                idx = int(choice) - 1
                if 0 <= idx < len(self.intents):
                    return self.intents[idx]
                else:
                    print("Invalid choice, accepting prediction")
                    return result['predicted_intent']
            except ValueError:
                print("Invalid input, accepting prediction")
                return result['predicted_intent']
    
    def run_interactive_session(self, num_predictions=10):
        """
        Run interactive prediction session
        
        Args:
            num_predictions: Number of predictions to make
        """
        print("\n" + "="*60)
        print("INTERACTIVE PREDICTION SESSION")
        print("="*60)
        print(f"\nPatient: {self.engine.patient_id}")
        print(f"Predictions to make: {num_predictions}")
        print("\nPress Ctrl+C to stop early\n")
        
        try:
            for i in range(num_predictions):
                print(f"\n{'='*60}")
                print(f"Prediction {i+1}/{num_predictions}")
                print(f"{'='*60}")
                
                input("Press Enter to start recording...")
                
                # Record and predict
                result = self.engine.predict_from_recording(
                    duration=3.0,
                    return_probabilities=True
                )
                
                # Get verification
                actual_intent = self.get_verification(result)
                
                # Verify
                is_correct = self.engine.verify_prediction(result, actual_intent)
                
                if is_correct:
                    print("\n✓ Prediction CORRECT")
                else:
                    print(f"\n✗ Prediction INCORRECT")
                    print(f"   Predicted: {result['predicted_intent']}")
                    print(f"   Actual: {actual_intent}")
                
                # Show running accuracy
                report = self.engine.get_accuracy_report()
                print(f"\nRunning accuracy: {report['overall_accuracy']:.1f}%")
                
        except KeyboardInterrupt:
            print("\n\nSession interrupted by user")
        
        # Final report
        self.show_final_report()
    
    def show_final_report(self):
        """Show final accuracy report"""
        report = self.engine.get_accuracy_report()
        
        print("\n" + "="*60)
        print("FINAL REPORT")
        print("="*60)
        print(f"\nOverall Accuracy: {report['overall_accuracy']:.1f}%")
        print(f"Total Predictions: {report['total_predictions']}")
        print(f"Verified: {report['verified_predictions']}")
        print(f"High Confidence Rate: {report['high_confidence_rate']:.1f}%")
        
        print("\nPer-Intent Accuracy:")
        for intent, data in report['per_intent_accuracy'].items():
            print(f"  {intent:12s}: {data['accuracy']:5.1f}% ({data['samples']} samples)")
        
        # Save feedback
        filepath = self.engine.save_feedback_for_retraining()
        print(f"\n✓ Feedback saved for future retraining")


# Example usage
if __name__ == "__main__":
    # Load patient model
    engine = IntentInferenceEngine(
        model_path='patient_models/patient_001/model.pt',
        patient_id='patient_001',
        confidence_threshold=0.7
    )
    
    # Single prediction test
    print("\n=== Testing single prediction ===")
    result = engine.predict_from_file(
        'test_audio/patient_001_yes_test.wav',
        return_probabilities=True
    )
    print(json.dumps(result, indent=2))
    
    # Interactive session
    interface = VerificationInterface(engine)
    interface.run_interactive_session(num_predictions=5)
