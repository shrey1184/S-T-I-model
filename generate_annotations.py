"""
Script to generate annotations.csv from the raw data structure
Maps audio files to their transcripts/prompts and creates intent labels
"""

import pandas as pd
from pathlib import Path
import re
from collections import defaultdict

def extract_intent_from_prompt(prompt_text):
    """
    Extract intent category from prompt text
    This is a simplified version - you may need to customize based on your needs
    """
    prompt = prompt_text.strip().lower()
    
    # Define intent categories based on prompt patterns
    if '[say' in prompt or 'repeatedly' in prompt:
        return 'repetition'
    elif any(word in prompt for word in ['pain', 'hurt', 'ache', 'discomfort']):
        return 'pain'
    elif any(word in prompt for word in ['help', 'need', 'want', 'require']):
        return 'assistance'
    elif any(word in prompt for word in ['yes', 'no', 'maybe', 'okay']):
        return 'affirmation'
    else:
        # For single words or phrases, categorize as communication
        return 'communication'

def generate_annotations(data_dir, output_file):
    """
    Generate annotations.csv from the data structure
    
    Format: audio_path, transcript, intent, speaker, session, severity
    """
    data_dir = Path(data_dir)
    annotations = []
    
    # Iterate through all speakers
    speakers = [d for d in data_dir.iterdir() if d.is_dir()]
    
    for speaker_dir in sorted(speakers):
        speaker_id = speaker_dir.name
        
        # Iterate through sessions
        sessions = [d for d in speaker_dir.iterdir() if d.is_dir() and d.name.startswith('Session')]
        
        for session_dir in sorted(sessions):
            session_id = session_dir.name
            
            # Check if wav_headMic directory exists
            audio_dir = session_dir / 'wav_headMic'
            prompts_dir = session_dir / 'prompts'
            
            if not audio_dir.exists() or not prompts_dir.exists():
                print(f"Skipping {speaker_id}/{session_id} - missing audio or prompts")
                continue
            
            # Get all audio files
            audio_files = sorted(audio_dir.glob('*.wav'))
            
            for audio_file in audio_files:
                # Get corresponding prompt file
                prompt_file = prompts_dir / f"{audio_file.stem}.txt"
                
                if prompt_file.exists():
                    with open(prompt_file, 'r', encoding='utf-8') as f:
                        transcript = f.read().strip()
                    
                    # Extract intent
                    intent = extract_intent_from_prompt(transcript)
                    
                    # Determine severity based on speaker ID
                    # F = Female, M = Male, C = Control (no dysarthria)
                    if 'C' in speaker_id:
                        severity = 'control'
                    else:
                        severity = 'dysarthric'
                    
                    # Create relative path from data directory
                    relative_path = audio_file.relative_to(data_dir.parent)
                    
                    annotations.append({
                        'audio_path': str(relative_path),
                        'transcript': transcript,
                        'intent': intent,
                        'speaker': speaker_id,
                        'session': session_id,
                        'severity': severity
                    })
                    
                    print(f"Processed: {speaker_id}/{session_id}/{audio_file.name}")
    
    # Create DataFrame
    df = pd.DataFrame(annotations)
    
    # Save to CSV
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    
    # Print statistics
    print(f"\n{'='*60}")
    print(f"Generated {len(df)} annotations")
    print(f"Saved to: {output_path}")
    print(f"\nIntent distribution:")
    print(df['intent'].value_counts())
    print(f"\nSpeaker distribution:")
    print(df['speaker'].value_counts())
    print(f"\nSeverity distribution:")
    print(df['severity'].value_counts())
    
    return df

if __name__ == "__main__":
    # Generate annotations
    data_dir = "data/raw_data_source"
    output_file = "data/annotations/annotations.csv"
    
    print("Generating annotations from dataset...")
    df = generate_annotations(data_dir, output_file)
    
    print(f"\nFirst few rows:")
    print(df.head(10))
