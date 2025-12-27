# 🧠 Speech-to-Intent Classification System - ML Development Plan

## 📋 Project Overview
Build a machine learning model that classifies impaired/dysarthric speech into a small set of predefined care intents (WATER, HELP, PAIN, TOILET, YES, NO) using Azure Machine Learning services.

---

## 🎯 Your Role: ML Engineer
You are responsible for:
- Data preparation and augmentation
- Model architecture design and training
- Azure ML pipeline setup
- Model deployment as REST endpoint
- Performance optimization

---

## 🏗️ ML Architecture Overview

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   Audio Input   │────▶│  Feature         │────▶│  Classification │
│   (2-5 sec)     │     │  Extraction      │     │  Model          │
└─────────────────┘     └──────────────────┘     └─────────────────┘
                               │                         │
                        ┌──────┴──────┐           ┌──────┴──────┐
                        │ - MFCC      │           │ - CNN/LSTM  │
                        │ - Mel Spec  │           │ - Wav2Vec   │
                        │ - Pitch     │           │ - Fine-tuned│
                        └─────────────┘           └─────────────┘
                                                        │
                                                        ▼
                                              ┌─────────────────┐
                                              │ Intent Output   │
                                              │ + Confidence    │
                                              └─────────────────┘
```

---

## 📅 7-Day Development Plan

### **Day 1: Azure ML Setup & Data Collection Strategy**

#### Morning (4 hrs)
- [ ] Create Azure ML Workspace:
  ```bash
  az ml workspace create --name speech-intent-ml --resource-group speech-intent-rg
  ```
- [ ] Set up Azure ML resources:
  ```
  - Compute instance (for development)
  - Compute cluster (for training)
  - Blob Storage (for datasets)
  - Container Registry (for model images)
  ```
- [ ] Configure development environment:
  ```bash
  pip install azure-ai-ml azureml-sdk librosa torch torchaudio transformers
  ```

#### Afternoon (4 hrs)
- [ ] Research and download public datasets:
  
  **Primary Datasets:**
  | Dataset | Description | Size |
  |---------|-------------|------|
  | TORGO | Dysarthric speech database | ~23 hrs |
  | UA-Speech | Dysarthric speech from cerebral palsy | ~9 hrs |
  | QoLT | Parkinson's speech | ~5 hrs |
  
  **Supplementary (for augmentation):**
  | Dataset | Purpose |
  |---------|---------|
  | Mozilla Common Voice | Clean speech for degradation |
  | LibriSpeech | Additional clean samples |

- [ ] Create data loading scripts
- [ ] Document data sources and licenses

#### Deliverables:
- Azure ML workspace configured
- Dataset inventory documented
- Data download scripts ready

---

### **Day 2: Data Preprocessing & Augmentation Pipeline**

#### Morning (4 hrs)
- [ ] Build audio preprocessing pipeline:
  ```python
  # preprocessing.py
  class AudioPreprocessor:
      def __init__(self, target_sr=16000, duration=3.0):
          self.target_sr = target_sr
          self.duration = duration
      
      def process(self, audio_path):
          # 1. Load audio
          waveform, sr = torchaudio.load(audio_path)
          
          # 2. Resample to 16kHz
          if sr != self.target_sr:
              resampler = torchaudio.transforms.Resample(sr, self.target_sr)
              waveform = resampler(waveform)
          
          # 3. Convert to mono
          if waveform.shape[0] > 1:
              waveform = torch.mean(waveform, dim=0, keepdim=True)
          
          # 4. Pad/trim to fixed duration
          target_length = int(self.duration * self.target_sr)
          waveform = self._pad_or_trim(waveform, target_length)
          
          # 5. Normalize
          waveform = waveform / (waveform.abs().max() + 1e-8)
          
          return waveform
  ```

#### Afternoon (4 hrs)
- [ ] Implement speech degradation augmentation:
  ```python
  # augmentation.py
  class DysarthricAugmentation:
      """Simulate dysarthric speech characteristics"""
      
      def add_phoneme_deletion(self, waveform, delete_ratio=0.1):
          """Randomly remove segments (simulates incomplete articulation)"""
          pass
      
      def add_timing_distortion(self, waveform, stretch_factor=1.3):
          """Irregular timing patterns"""
          pass
      
      def add_tremor(self, waveform, frequency=5.0, intensity=0.1):
          """Add vocal tremor effect"""
          pass
      
      def reduce_clarity(self, waveform, blur_kernel=5):
          """Reduce phoneme clarity"""
          pass
      
      def add_inconsistency(self, waveform):
          """Add random pitch/volume variations"""
          pass
  ```
- [ ] Create balanced dataset:
  ```
  Intent Classes:
  - WATER:  500 samples (real + augmented)
  - HELP:   500 samples
  - PAIN:   500 samples
  - TOILET: 500 samples
  - YES:    500 samples
  - NO:     500 samples
  ─────────────────────────
  Total:    3000 samples
  
  Split: 70% train / 15% val / 15% test
  ```

#### Deliverables:
- Preprocessing pipeline complete
- Augmentation strategies implemented
- Balanced dataset created

---

### **Day 3: Feature Extraction & Model Architecture Design**

#### Morning (4 hrs)
- [ ] Implement feature extraction:
  ```python
  # features.py
  class FeatureExtractor:
      def __init__(self):
          self.n_mfcc = 40
          self.n_mels = 128
          self.hop_length = 512
          self.n_fft = 2048
      
      def extract_mel_spectrogram(self, waveform, sr=16000):
          mel_spec = torchaudio.transforms.MelSpectrogram(
              sample_rate=sr,
              n_fft=self.n_fft,
              hop_length=self.hop_length,
              n_mels=self.n_mels
          )(waveform)
          # Log scale
          mel_spec = torchaudio.transforms.AmplitudeToDB()(mel_spec)
          return mel_spec
      
      def extract_mfcc(self, waveform, sr=16000):
          mfcc = torchaudio.transforms.MFCC(
              sample_rate=sr,
              n_mfcc=self.n_mfcc,
              melkwargs={'n_mels': self.n_mels}
          )(waveform)
          return mfcc
  ```

#### Afternoon (4 hrs)
- [ ] Design model architectures (choose 2 to compare):

  **Option A: CNN + LSTM (Lightweight)**
  ```python
  class IntentClassifierCNN(nn.Module):
      def __init__(self, num_classes=6):
          super().__init__()
          self.conv_layers = nn.Sequential(
              nn.Conv2d(1, 32, kernel_size=3, padding=1),
              nn.BatchNorm2d(32),
              nn.ReLU(),
              nn.MaxPool2d(2),
              nn.Conv2d(32, 64, kernel_size=3, padding=1),
              nn.BatchNorm2d(64),
              nn.ReLU(),
              nn.MaxPool2d(2),
              nn.Conv2d(64, 128, kernel_size=3, padding=1),
              nn.BatchNorm2d(128),
              nn.ReLU(),
              nn.AdaptiveAvgPool2d((4, 4))
          )
          self.lstm = nn.LSTM(128*4, 256, batch_first=True, bidirectional=True)
          self.classifier = nn.Sequential(
              nn.Linear(512, 128),
              nn.ReLU(),
              nn.Dropout(0.3),
              nn.Linear(128, num_classes)
          )
      
      def forward(self, x):
          x = self.conv_layers(x)
          x = x.view(x.size(0), x.size(1), -1).permute(0, 2, 1)
          x, _ = self.lstm(x)
          x = x[:, -1, :]
          return self.classifier(x)
  ```

  **Option B: Wav2Vec 2.0 Fine-tuned (Higher Accuracy)**
  ```python
  from transformers import Wav2Vec2ForSequenceClassification
  
  class IntentClassifierWav2Vec(nn.Module):
      def __init__(self, num_classes=6):
          super().__init__()
          self.wav2vec = Wav2Vec2ForSequenceClassification.from_pretrained(
              "facebook/wav2vec2-base",
              num_labels=num_classes
          )
          # Freeze base layers initially
          for param in self.wav2vec.wav2vec2.parameters():
              param.requires_grad = False
      
      def unfreeze_layers(self, num_layers=4):
          """Gradually unfreeze for fine-tuning"""
          for layer in self.wav2vec.wav2vec2.encoder.layers[-num_layers:]:
              for param in layer.parameters():
                  param.requires_grad = True
  ```

#### Deliverables:
- Feature extraction pipeline
- Two model architectures implemented
- Ready for training

---

### **Day 4: Model Training on Azure ML**

#### Morning (4 hrs)
- [ ] Create Azure ML training script:
  ```python
  # train.py
  import argparse
  from azureml.core import Run
  
  def train(args):
      run = Run.get_context()
      
      # Load data
      train_loader, val_loader = get_data_loaders(args.data_path, args.batch_size)
      
      # Initialize model
      model = IntentClassifierCNN(num_classes=6)
      
      # Training loop
      optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
      criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
      
      for epoch in range(args.epochs):
          train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion)
          val_loss, val_acc = validate(model, val_loader, criterion)
          
          # Log metrics to Azure ML
          run.log('train_loss', train_loss)
          run.log('train_accuracy', train_acc)
          run.log('val_loss', val_loss)
          run.log('val_accuracy', val_acc)
          
          # Save best model
          if val_acc > best_acc:
              torch.save(model.state_dict(), 'outputs/best_model.pth')
              best_acc = val_acc
  ```

#### Afternoon (4 hrs)
- [ ] Configure Azure ML experiment:
  ```python
  # submit_training.py
  from azureml.core import Workspace, Experiment, Environment, ScriptRunConfig
  from azureml.core.compute import ComputeTarget
  
  ws = Workspace.from_config()
  compute_target = ComputeTarget(workspace=ws, name='gpu-cluster')
  
  env = Environment.from_conda_specification(
      name='speech-intent-env',
      file_path='environment.yml'
  )
  
  src = ScriptRunConfig(
      source_directory='./src',
      script='train.py',
      arguments=[
          '--data_path', dataset.as_mount(),
          '--epochs', 50,
          '--batch_size', 32,
          '--lr', 1e-4
      ],
      compute_target=compute_target,
      environment=env
  )
  
  experiment = Experiment(ws, 'intent-classification')
  run = experiment.submit(src)
  ```
- [ ] Train both model variants
- [ ] Compare results and select best

#### Deliverables:
- Training pipeline on Azure ML
- Model trained and logged
- Metrics tracked in Azure ML

---

### **Day 5: Model Optimization & Evaluation**

#### Morning (4 hrs)
- [ ] Comprehensive model evaluation:
  ```python
  # evaluate.py
  from sklearn.metrics import classification_report, confusion_matrix
  
  def evaluate_model(model, test_loader):
      model.eval()
      all_preds = []
      all_labels = []
      all_probs = []
      
      with torch.no_grad():
          for batch in test_loader:
              outputs = model(batch['features'])
              probs = F.softmax(outputs, dim=1)
              preds = outputs.argmax(dim=1)
              
              all_preds.extend(preds.cpu().numpy())
              all_labels.extend(batch['labels'].cpu().numpy())
              all_probs.extend(probs.cpu().numpy())
      
      # Per-class metrics
      report = classification_report(
          all_labels, all_preds,
          target_names=['WATER', 'HELP', 'PAIN', 'TOILET', 'YES', 'NO']
      )
      
      # Confusion matrix
      cm = confusion_matrix(all_labels, all_preds)
      
      return report, cm, np.array(all_probs)
  ```

- [ ] Analyze failure cases:
  ```python
  def analyze_failures(test_data, predictions, confidences):
      failures = []
      for i, (true, pred, conf) in enumerate(zip(test_data.labels, predictions, confidences)):
          if true != pred:
              failures.append({
                  'index': i,
                  'true_label': INTENTS[true],
                  'predicted': INTENTS[pred],
                  'confidence': conf[pred],
                  'audio_path': test_data.paths[i]
              })
      return failures
  ```

#### Afternoon (4 hrs)
- [ ] Implement confidence thresholding:
  ```python
  def classify_with_confidence(model, audio, threshold_high=0.7, threshold_low=0.4):
      probs = F.softmax(model(audio), dim=1)
      max_prob, pred = probs.max(dim=1)
      
      if max_prob >= threshold_high:
          return {'intent': INTENTS[pred], 'confidence': 'high', 'score': max_prob.item()}
      elif max_prob >= threshold_low:
          # Return top 2 options
          top2 = probs.topk(2)
          return {
              'intent': INTENTS[top2.indices[0]],
              'alternatives': [INTENTS[top2.indices[1]]],
              'confidence': 'medium',
              'score': max_prob.item()
          }
      else:
          return {'intent': None, 'confidence': 'low', 'score': max_prob.item()}
  ```
- [ ] Model optimization (if needed):
  - Hyperparameter tuning
  - Learning rate scheduling
  - Data augmentation adjustments

#### Deliverables:
- Comprehensive evaluation report
- Confidence thresholding implemented
- Model optimized for production

---

### **Day 6: Model Deployment to Azure**

#### Morning (4 hrs)
- [ ] Create inference script:
  ```python
  # score.py
  import json
  import torch
  import torchaudio
  from azureml.core.model import Model
  
  def init():
      global model, preprocessor, feature_extractor
      
      model_path = Model.get_model_path('intent-classifier')
      model = IntentClassifierCNN(num_classes=6)
      model.load_state_dict(torch.load(model_path))
      model.eval()
      
      preprocessor = AudioPreprocessor()
      feature_extractor = FeatureExtractor()
  
  def run(raw_data):
      try:
          data = json.loads(raw_data)
          audio_url = data['audio_url']
          
          # Download and process audio
          waveform = download_and_load_audio(audio_url)
          waveform = preprocessor.process(waveform)
          features = feature_extractor.extract_mel_spectrogram(waveform)
          
          # Inference
          with torch.no_grad():
              output = model(features.unsqueeze(0))
              probs = torch.softmax(output, dim=1)
          
          result = classify_with_confidence(probs)
          
          return json.dumps(result)
      
      except Exception as e:
          return json.dumps({'error': str(e)})
  ```

#### Afternoon (4 hrs)
- [ ] Deploy to Azure ML endpoint:
  ```python
  # deploy.py
  from azureml.core import Workspace, Model
  from azureml.core.webservice import AciWebservice
  from azureml.core.model import InferenceConfig
  
  ws = Workspace.from_config()
  
  # Register model
  model = Model.register(
      workspace=ws,
      model_path='outputs/best_model.pth',
      model_name='intent-classifier',
      tags={'type': 'speech-intent', 'framework': 'pytorch'}
  )
  
  # Inference config
  inference_config = InferenceConfig(
      entry_script='score.py',
      environment=deployment_env
  )
  
  # Deployment config
  deployment_config = AciWebservice.deploy_configuration(
      cpu_cores=2,
      memory_gb=4,
      auth_enabled=True
  )
  
  # Deploy
  service = Model.deploy(
      workspace=ws,
      name='intent-classifier-endpoint',
      models=[model],
      inference_config=inference_config,
      deployment_config=deployment_config
  )
  service.wait_for_deployment(show_output=True)
  
  print(f"Endpoint: {service.scoring_uri}")
  print(f"API Key: {service.get_keys()[0]}")
  ```
- [ ] Test deployed endpoint
- [ ] Share endpoint URL and key with fullstack team

#### Deliverables:
- Model deployed to Azure ML endpoint
- Endpoint URL and authentication shared
- Basic load testing completed

---

### **Day 7: Integration Testing & Documentation**

#### Morning (4 hrs)
- [ ] Integration testing with fullstack:
  ```python
  # test_integration.py
  import requests
  
  def test_endpoint(audio_url):
      endpoint = "https://your-endpoint.azureml.net/score"
      headers = {
          "Authorization": f"Bearer {API_KEY}",
          "Content-Type": "application/json"
      }
      
      response = requests.post(
          endpoint,
          headers=headers,
          json={"audio_url": audio_url}
      )
      
      return response.json()
  
  # Test with sample audio files
  test_cases = [
      ("test_water.wav", "WATER"),
      ("test_help.wav", "HELP"),
      ("test_pain.wav", "PAIN"),
  ]
  
  for audio, expected in test_cases:
      result = test_endpoint(f"{BLOB_URL}/{audio}")
      print(f"Expected: {expected}, Got: {result['intent']}, Confidence: {result['score']}")
  ```

#### Afternoon (4 hrs)
- [ ] Performance monitoring setup:
  ```python
  # Add Application Insights logging
  from opencensus.ext.azure.log_exporter import AzureLogHandler
  
  logger.addHandler(AzureLogHandler(connection_string=APP_INSIGHTS_KEY))
  
  def run(raw_data):
      start_time = time.time()
      result = inference(raw_data)
      latency = time.time() - start_time
      
      logger.info('Inference completed', extra={
          'custom_dimensions': {
              'latency_ms': latency * 1000,
              'intent': result['intent'],
              'confidence': result['score']
          }
      })
      
      return result
  ```
- [ ] Documentation:
  - Model card (architecture, training data, limitations)
  - API documentation
  - Performance benchmarks

#### Deliverables:
- Integration tests passing
- Monitoring configured
- Complete documentation

---

## 🔧 Tech Stack

### ML Frameworks
- **PyTorch** (primary)
- **torchaudio** (audio processing)
- **Transformers** (Wav2Vec if used)
- **librosa** (audio analysis)
- **scikit-learn** (evaluation metrics)

### Azure Services
| Service | Purpose |
|---------|---------|
| Azure ML Workspace | Experiment tracking, model registry |
| Azure ML Compute | Training infrastructure |
| Azure ML Endpoints | Model deployment |
| Azure Blob Storage | Dataset storage |
| Application Insights | Monitoring |

---

## 📁 Folder Structure

```
/speech-intent-ml
├── /data
│   ├── /raw                # Original datasets
│   ├── /processed          # Preprocessed audio
│   └── /augmented          # Augmented samples
├── /src
│   ├── preprocessing.py    # Audio preprocessing
│   ├── augmentation.py     # Data augmentation
│   ├── features.py         # Feature extraction
│   ├── models.py           # Model architectures
│   ├── train.py            # Training script
│   ├── evaluate.py         # Evaluation metrics
│   └── score.py            # Inference script
├── /notebooks
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing_test.ipynb
│   └── 03_model_comparison.ipynb
├── /configs
│   └── training_config.yaml
├── /outputs
│   └── models/
├── environment.yml
└── README.md
```

---

## 📊 Target Metrics

| Metric | Target | Critical |
|--------|--------|----------|
| Overall Accuracy | >85% | >75% |
| Per-class Recall | >80% | >70% |
| Inference Latency | <500ms | <1000ms |
| High-confidence Precision | >95% | >90% |

---

## 🔌 API Response Format

```json
{
  "intent": "WATER",
  "confidence": "high",
  "score": 0.87,
  "alternatives": [
    {"intent": "HELP", "score": 0.08}
  ],
  "processing_time_ms": 234
}
```

### Confidence Levels:
- **high** (≥0.7): Single intent returned
- **medium** (0.4-0.7): Primary + alternative intents
- **low** (<0.4): Fallback to manual selection suggested

---

## 🤝 Coordination with Fullstack Team

### What you provide:
- [ ] ML endpoint URL
- [ ] API authentication key
- [ ] Response format specification
- [ ] Expected latency metrics
- [ ] Confidence threshold documentation

### What you need from them:
- [ ] Audio file format (WAV, 16kHz, mono preferred)
- [ ] Blob Storage URL where audio will be uploaded
- [ ] Expected request volume
- [ ] Timeout requirements

---

## ⚠️ Important Considerations

### Data Privacy
- No raw audio stored after processing
- Model doesn't memorize patient voices
- Logs anonymized

### Model Limitations
- Trained on specific intent set only
- Requires 2-5 second audio clips
- Performance varies with severe impairment levels
- Background noise may reduce accuracy

### Fallback Strategy
When confidence is low:
1. Return all intents with probabilities
2. Fullstack shows intent grid for manual selection
3. User correction logged for future improvement

---

## ✅ Definition of Done

- [ ] Model achieves >80% accuracy on test set
- [ ] Deployed endpoint responds in <500ms
- [ ] Confidence thresholding working correctly
- [ ] Integration with fullstack tested
- [ ] Documentation complete
- [ ] Monitoring configured

---

## 📞 Daily Sync Points

| Day | Sync Topic |
|-----|------------|
| Day 1 | Confirm audio format with fullstack |
| Day 2 | Share preprocessing requirements |
| Day 3 | Discuss model output format |
| Day 4 | Share training progress |
| Day 5 | Provide test endpoint |
| Day 6 | Deploy production endpoint |
| Day 7 | Joint integration testing |

---

## 📚 Reference Resources

### Datasets
- [TORGO Database](http://www.cs.toronto.edu/~complingweb/data/TORGO/torgo.html)
- [UA-Speech Database](http://www.isle.illinois.edu/sst/data/UASpeech/)
- [Mozilla Common Voice](https://commonvoice.mozilla.org/)

### Papers
- "Automatic Speech Recognition for Dysarthric Speech" (2019)
- "Wav2Vec 2.0: A Framework for Self-Supervised Learning of Speech Representations"

### Azure ML Docs
- [Azure ML Python SDK](https://docs.microsoft.com/azure/machine-learning/)
- [Deploy models with Azure ML](https://docs.microsoft.com/azure/machine-learning/how-to-deploy-and-where)

---

**Good luck! 🚀 Build something that truly helps people communicate.**
