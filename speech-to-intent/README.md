# Speech-to-Intent

A speech-to-intent classification system using deep learning.

## Setup

1. Create and activate virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Project Structure

```
speech-to-intent/
├── venv/                  # Virtual environment
├── requirements.txt       # Python dependencies
├── .gitignore            # Git ignore rules
└── README.md             # This file
```

## Dependencies

- PyTorch & TorchAudio - Deep learning framework
- Transformers - Pre-trained models (Hugging Face)
- Librosa - Audio processing
- Scikit-learn - Machine learning utilities
- Matplotlib & Seaborn - Visualization
- Pandas & NumPy - Data manipulation
