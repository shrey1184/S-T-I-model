# Dataset README: Speech and Articulatory Data for Motor-Impaired Speakers

## Overview

This dataset contains multimodal speech production data from speakers with varying degrees of motor impairment, specifically dysarthria. It includes acoustic recordings, articulatory movement data (EMA), phonetic annotations, and clinical assessment information.

**Primary Use Case:** Training speech-to-intent models for motor-impaired patients who have difficulty producing clear speech.

## Dataset Structure

### Subject Organization

The dataset is organized by subject ID with the following naming convention:
- **F##**: Female speakers with dysarthria (e.g., F01, F03, F04)
- **FC##**: Female control speakers (e.g., FC01, FC02, FC03)
- **M##**: Male speakers with dysarthria (e.g., M01, M02, M03, M04, M05)
- **MC##**: Male control speakers (e.g., MC01, MC02, MC03, MC04)

Each subject has:
- **Notes/** - Clinical assessment data
- **Session#/** - One or more recording sessions

### Session Data Types

Each session may contain different combinations of the following data types:

#### 1. **Audio Files**

Three types of audio recordings:

- **wav_headMic/** - Audio recorded with head-mounted microphone
  - Format: WAV audio files (e.g., `0001.wav`, `0002.wav`, ...)
  - Highest quality, closest to speaker's mouth
  - Recommended for acoustic analysis

- **wav_arrayMic/** - Audio recorded with microphone array
  - Format: WAV audio files
  - Captures spatial audio information
  - Multiple channels available in some recordings

- **wavall/** - Combined/processed audio files
  - All available audio channels
  - Found in sessions with EMA data

#### 2. **Speech Prompts**

- **prompts/** - Text files containing the speech prompts
  - Format: Plain text files (e.g., `0001.txt`, `0002.txt`, ...)
  - Content: Single word or phrase per file
  - Examples: 
    - `[say Ah-P-Eee repeatedly]` - Repetitive phoneme tasks
    - `feet` - Single word utterances
    - `beta` - Single word utterances
  - Maps 1:1 with audio files by filename

#### 3. **Phonetic Annotations**

- **phn_arrayMic/** or **phn_headMic/** - Phoneme-level transcriptions
  - Format: `.PHN` files
  - Content: Time-aligned phoneme labels
  - Structure: Start_time End_time Phoneme_label (in samples)
  - Example:
    ```
    0 17400 sil
    17400 21680 ae
    21680 23240 p
    23240 27080 iy
    ```

#### 4. **Electromagnetic Articulography (EMA) Data**

EMA tracks tongue, lip, and jaw movements during speech production using electromagnetic sensors.

- **EMA** - Raw EMA marker (appears as empty marker file)
  
- **pos/** - Processed position data (3D coordinates)
  - Format: Binary `.pos` files
  - Content: X, Y, Z coordinates of articulatory sensors
  - Typical sensors: tongue tip, tongue body, tongue dorsum, lips, jaw
  - Binary float data representing millimeter positions
  - 200-500KB per utterance

- **rawpos/** - Raw, uncalibrated position data
  - Format: Binary `.pos` files
  - Larger files (200KB-700KB per utterance)
  - Contains raw sensor readings before calibration

- **normpos/** - Normalized position data
  - Format: `.pos.mat` MATLAB files
  - Found in subject M01
  - Normalized to speaker-independent coordinate system

#### 5. **Amplitude Data**

- **amps/** - Amplitude/energy profiles
  - Format: Binary `.amp` files
  - Content: Time-varying amplitude measurements from EMA sensors
  - Signal strength indicators for quality control

#### 6. **Alignment Information**

- **alignment.txt** - Synchronization data between recording sources
  - Format: Space-separated text file
  - Structure: `filename offset_value`
  - Example:
    ```
    F01\Session1\wav_arrayMic\ F01\Session1\wav_headMic
    0001.wav 5725
    0002.wav 4836
    0003.wav 6354
    ```
  - Offset values are in samples for audio synchronization
  - Critical for aligning multi-microphone recordings

#### 7. **Calibration Data**

- **Calibration files** (various names)
  - Format: Plain text with channel phase information
  - Examples: `calib feb292008.txt`, `march12Calib3.txt`, `april232008cal2.txt`
  - Content: EMA system calibration parameters
  - Contains 12-channel phase corrections for sensor positioning
  - Example structure:
    ```
    __channel1_phase  -176.66458  -41.90684  114.09491  ...
    __channel2_phase  3.51587  138.31829  -65.74968  ...
    ```

#### 8. **Video Data**

- **VIDEO/** - Video recordings of speech production
  - Currently empty directories (videos not included or separate)
  - Would contain frontal/profile video of speaker's face
  - Used for visual speech analysis

#### 9. **Log Files**

- **log/** - Session logging information
  - Found in some sessions (e.g., M01/Session1)
  - Contains experimental metadata

### Clinical Assessment Files

Each subject has a **Notes/** folder containing clinical assessment data:

**Format:** CSV files named by subject ID (e.g., `F01.csv`, `M02.csv`)

**Content:** Detailed clinical assessment including:
- **Demographics:**
  - Gender
  - Date of Birth
  - Control/Patient status

- **Clinical Ratings:** (Scale: a=normal, b=mild, c=moderate, d=marked, e=severe)
  - **Reflexes:** Cough, Swallow, Drool
  - **Respiration:** At rest, in speech
  - **Lips:** At rest, spread, seal, alternate, in speech
  - **Jaw:** At rest, in speech
  - **Palate:** Fluid control, maintenance, in speech
  - **Laryngeal:** Timing, pitch, volume, in speech
  - **Tongue:** At rest, protrusion, elevation, lateral movement

**Example:**
```csv
Gender,Male,
DOB,01-Jul-51,
Control,No,
Assessment,,
Date,09-Jul-08,
Reflex,Cough,a
,Swallow,a
Lips,Seal,c/d
Laryngeal,Pitch,e
```

## Data Availability by Subject

### Complete Data (All Modalities)
- FC01, FC03, M01: Audio + EMA + Phonetic + Clinical

### Audio + Clinical Only
- F01, F03 (Session1), F04 (Session1)
- M02, M03, M04, M05
- MC01, MC02, MC03, MC04
- FC02 (Session2)

### Mixed Sessions
- F03: Session1 (audio only), Sessions 2-3 (full EMA)
- F04: Session1 (audio only), Session2 (full EMA)
- FC02: Session2 (audio only), Session3 (full EMA)

## File Naming Convention

All data files follow a consistent numbering scheme:
- Format: `####.ext` (e.g., `0001.wav`, `0001.txt`, `0001.PHN`, `0001.pos`)
- Zero-padded 4-digit numbers
- Corresponding files across modalities share the same number
- Typical range: 0001 to 0134 (varies by session)

## Typical Data Pipeline

For a single utterance (e.g., utterance 0025):

1. **Prompt:** `prompts/0025.txt` → "feet"
2. **Audio:** `wav_headMic/0025.wav` → Acoustic waveform
3. **Phonetic:** `phn_headMic/0025.PHN` → Time-aligned phonemes
4. **Articulatory:** `pos/0025.pos` → 3D tongue/lip positions
5. **Clinical:** `Notes/F01.csv` → Speaker impairment profile

## Usage Recommendations

### For Speech Recognition/Intent Classification:
1. Use **wav_headMic/** for cleanest audio
2. Combine with **prompts/** for ground truth text
3. Use **Notes/** CSV files to understand impairment severity
4. **phn_arrayMic/** or **phn_headMic/** for phoneme-level analysis

### For Articulatory Analysis:
1. Start with **pos/** (processed position data)
2. Use **calibration files** to understand sensor setup
3. Check **amps/** for signal quality indicators
4. Use **alignment.txt** to sync with audio

### For Patient-Specific Modeling:
1. Extract clinical features from **Notes/** CSV
2. Compare patient recordings to control subjects (FC##, MC##)
3. Use multiple sessions of same patient for consistency analysis

## Technical Specifications

### Audio Files
- Format: WAV (uncompressed)
- Sample rate: Varies by recording (typically 16kHz or 22.05kHz)
- Channels: Mono (headMic) or Multi-channel (arrayMic)

### EMA Data
- Sampling rate: ~200Hz (typical for EMA)
- Coordinate system: 3D Cartesian (X, Y, Z in mm)
- Number of sensors: ~12 channels (includes reference sensors)

### Phonetic Annotation
- Time units: Samples (not seconds)
- Label set: Standard phoneme symbols (IPA-based)
- Includes silence markers (`sil`)

## Missing or Incomplete Data

- **VIDEO folders:** Present but empty (video files not included)
- **Some sessions:** Not all subjects have all session types
- **EMA data:** Only available for subjects with Session2/Session3 or certain Session1s
- **Normpos:** Only found in M01

## Quality Indicators

- Subjects with **control** designation (FC##, MC##) have normal speech
- Clinical rating scale in CSV: **a** (best) to **e** (worst)
- **amps/** files can indicate sensor attachment quality
- **alignment.txt** offsets help validate multi-channel synchronization

## Citation and Source

This appears to be dysarthric speech data collected with electromagnetic articulography (EMA), likely from a research institution studying motor speech disorders. The data structure is consistent with the TORGO, MOCHA, or similar dysarthric speech databases.

## Contact for Questions

For questions about specific data formats or missing information, refer to:
- Main project README: [Readme.md](../Readme.md)
- ML documentation: [docs/Readme_ML.md](../docs/Readme_ML.md)
- Full stack documentation: [docs/Readme_fullstack.md](../docs/Readme_fullstack.md)

---

**Last Updated:** December 27, 2025
