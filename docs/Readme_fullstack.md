# 🎤 Speech-to-Intent Communication System - Fullstack Development Plan

## 📋 Project Overview
Build a web/mobile application that enables motor-speech impaired patients to communicate basic needs through an impaired speech recognition system powered by Azure ML.

---

## 🎯 Your Role: Fullstack Developer
You are responsible for:
- Frontend application (Patient & Caregiver interfaces)
- Backend API services
- Azure infrastructure setup
- Real-time communication
- Integration with ML model

---

## 🏗️ Architecture Overview

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   Patient App   │────▶│  Azure App       │────▶│  Azure ML       │
│   (React/PWA)   │     │  Service + API   │     │  Endpoint       │
└─────────────────┘     └──────────────────┘     └─────────────────┘
                               │
        ┌──────────────────────┼──────────────────────┐
        ▼                      ▼                      ▼
┌───────────────┐    ┌─────────────────┐    ┌─────────────────┐
│ Azure Cosmos  │    │ Azure SignalR   │    │ Azure Blob      │
│ DB (Patient   │    │ (Real-time      │    │ Storage (Audio) │
│ Profiles)     │    │ Notifications)  │    │                 │
└───────────────┘    └─────────────────┘    └─────────────────┘
```

---

## 📅 7-Day Development Plan

### **Day 1: Azure Infrastructure Setup**

#### Morning (4 hrs)
- [ ] Create Azure Resource Group: `speech-intent-rg`
- [ ] Set up Azure services:
  ```
  - Azure App Service (Node.js/Python backend)
  - Azure Static Web Apps (React frontend)
  - Azure Cosmos DB (patient profiles, intent logs)
  - Azure Blob Storage (temporary audio storage)
  - Azure SignalR Service (real-time caregiver alerts)
  ```

#### Afternoon (4 hrs)
- [ ] Configure Azure AD B2C for authentication
- [ ] Set up environment variables and Key Vault
- [ ] Create basic CI/CD pipeline with GitHub Actions
- [ ] Document all connection strings and endpoints

#### Deliverables:
- All Azure resources provisioned
- Basic deployment pipeline working
- Environment configuration complete

---

### **Day 2: Backend API Development**

#### Morning (4 hrs)
- [ ] Initialize backend project (Node.js + Express or Python + FastAPI)
- [ ] Create core API structure:
  ```
  /api
  ├── /auth          # Authentication endpoints
  ├── /patients      # Patient CRUD operations
  ├── /intents       # Intent submission & history
  ├── /caregivers    # Caregiver management
  └── /audio         # Audio upload handling
  ```

#### Afternoon (4 hrs)
- [ ] Implement audio upload endpoint:
  ```javascript
  POST /api/audio/upload
  - Accept: multipart/form-data (audio blob)
  - Store in Azure Blob Storage
  - Return blob URL for ML processing
  ```
- [ ] Create intent submission flow:
  ```javascript
  POST /api/intents/process
  - Receive audio URL
  - Call ML endpoint (placeholder)
  - Store result in Cosmos DB
  - Trigger SignalR notification
  ```
- [ ] Set up Cosmos DB models:
  ```javascript
  Patient: { id, name, caregivers[], customIntents[], created }
  IntentLog: { id, patientId, intent, confidence, timestamp, verified }
  Caregiver: { id, name, patients[], notificationPrefs }
  ```

#### Deliverables:
- Working REST API with core endpoints
- Cosmos DB integration
- Audio upload to Blob Storage

---

### **Day 3: Patient Interface (Frontend)**

#### Morning (4 hrs)
- [ ] Initialize React project with Vite
- [ ] Set up project structure:
  ```
  /src
  ├── /components
  │   ├── RecordButton.jsx      # Big, accessible record button
  │   ├── IntentDisplay.jsx     # Shows detected intent
  │   ├── ConfirmationPanel.jsx # Yes/No verification
  │   └── IntentGrid.jsx        # Visual intent icons
  ├── /hooks
  │   └── useAudioRecorder.js   # Web Audio API hook
  ├── /services
  │   └── api.js                # API client
  └── /pages
      └── PatientDashboard.jsx
  ```

#### Afternoon (4 hrs)
- [ ] Implement audio recording:
  ```javascript
  // useAudioRecorder.js
  - Start/stop recording (2-5 seconds)
  - Convert to WAV/WebM format
  - Handle permissions gracefully
  ```
- [ ] Build main patient interface:
  ```
  ┌─────────────────────────────────────┐
  │                                     │
  │     [LARGE RECORD BUTTON]           │
  │     "Press and speak"               │
  │                                     │
  ├─────────────────────────────────────┤
  │                                     │
  │     🚰 WATER    🆘 HELP             │
  │     😣 PAIN     🚽 TOILET           │
  │     ✅ YES      ❌ NO               │
  │                                     │
  │     (Visual feedback area)          │
  │                                     │
  └─────────────────────────────────────┘
  ```
- [ ] Implement accessibility features:
  - Large touch targets (min 48px)
  - High contrast colors
  - Simple animations for feedback

#### Deliverables:
- Working patient recording interface
- Audio capture functionality
- Accessible, simple UI

---

### **Day 4: Intent Display & Verification Flow**

#### Morning (4 hrs)
- [ ] Build intent result display:
  ```jsx
  // IntentDisplay.jsx
  - Large icon for detected intent
  - Spoken feedback (Web Speech API)
  - Confidence indicator (optional)
  ```
- [ ] Implement verification flow:
  ```
  1. Show detected intent with large icon
  2. Display "Is this correct?" with YES/NO
  3. If YES → Confirm and notify caregiver
  4. If NO → Show intent grid for manual selection
  ```

#### Afternoon (4 hrs)
- [ ] Create intent grid for manual fallback:
  ```jsx
  // IntentGrid.jsx
  - 6 large, tappable intent buttons
  - Icons with text labels
  - Quick selection without speech
  ```
- [ ] Add visual/audio feedback:
  - Success animation
  - Error handling with retry
  - Loading states during ML processing

#### Deliverables:
- Complete patient flow (record → result → verify)
- Manual intent selection fallback
- Audio/visual feedback system

---

### **Day 5: Caregiver Dashboard & Real-time Notifications**

#### Morning (4 hrs)
- [ ] Build caregiver dashboard:
  ```
  ┌─────────────────────────────────────────────────────┐
  │  👤 Caregiver Dashboard                             │
  ├─────────────────────────────────────────────────────┤
  │  Active Patients:                                   │
  │  ┌──────────┐ ┌──────────┐ ┌──────────┐            │
  │  │ Patient A│ │ Patient B│ │ Patient C│            │
  │  │ 🟢 Active│ │ 🟡 Idle  │ │ 🟢 Active│            │
  │  └──────────┘ └──────────┘ └──────────┘            │
  ├─────────────────────────────────────────────────────┤
  │  Recent Alerts:                                     │
  │  🚰 Patient A requested WATER (2 min ago) [✓]      │
  │  🆘 Patient C requested HELP (5 min ago) [✓]       │
  │  😣 Patient A reported PAIN (10 min ago) [✓]       │
  └─────────────────────────────────────────────────────┘
  ```

#### Afternoon (4 hrs)
- [ ] Implement Azure SignalR integration:
  ```javascript
  // Real-time notification flow
  1. Patient submits intent
  2. Backend processes and stores
  3. SignalR broadcasts to caregiver(s)
  4. Caregiver dashboard updates instantly
  5. Push notification (optional)
  ```
- [ ] Add caregiver actions:
  - Acknowledge alert
  - Mark as resolved
  - View patient history

#### Deliverables:
- Caregiver dashboard with patient overview
- Real-time SignalR notifications
- Alert management system

---

### **Day 6: ML Integration & Testing**

#### Morning (4 hrs)
- [ ] Integrate with ML endpoint:
  ```javascript
  // services/mlService.js
  async function classifyIntent(audioUrl) {
    const response = await fetch(ML_ENDPOINT, {
      method: 'POST',
      headers: { 'Authorization': `Bearer ${ML_KEY}` },
      body: JSON.stringify({ audio_url: audioUrl })
    });
    return response.json();
    // Returns: { intent: "WATER", confidence: 0.87 }
  }
  ```
- [ ] Handle ML response scenarios:
  - High confidence (>0.7): Show single intent
  - Medium confidence (0.4-0.7): Show top 2 options
  - Low confidence (<0.4): Show full grid

#### Afternoon (4 hrs)
- [ ] End-to-end testing:
  - Record → Upload → ML → Display → Verify → Notify
- [ ] Error handling:
  - Network failures
  - ML timeout
  - Audio recording issues
- [ ] Performance optimization:
  - Audio compression before upload
  - Caching static assets
  - Lazy loading

#### Deliverables:
- Full ML integration working
- Error handling complete
- Tested end-to-end flow

---

### **Day 7: Polish, PWA & Deployment**

#### Morning (4 hrs)
- [ ] Convert to Progressive Web App:
  ```javascript
  // Enable offline basic functionality
  // Add to home screen capability
  // Service worker for caching
  ```
- [ ] Final UI polish:
  - Loading states
  - Animations
  - Responsive design (tablet-first)

#### Afternoon (4 hrs)
- [ ] Final deployment:
  - Deploy frontend to Azure Static Web Apps
  - Deploy backend to Azure App Service
  - Configure custom domain (optional)
  - Set up monitoring with Application Insights
- [ ] Documentation:
  - API documentation
  - User guide (patient + caregiver)
  - Deployment guide

#### Deliverables:
- Production-ready deployed application
- PWA enabled for tablet use
- Complete documentation

---

## 🔧 Tech Stack

### Frontend
- **Framework**: React 18 + Vite
- **UI Library**: Tailwind CSS (accessibility-focused)
- **State Management**: React Context + useReducer
- **Audio**: Web Audio API + MediaRecorder
- **Real-time**: @microsoft/signalr

### Backend
- **Runtime**: Node.js 18+ OR Python 3.10+
- **Framework**: Express.js OR FastAPI
- **Database**: Azure Cosmos DB (MongoDB API)
- **Storage**: Azure Blob Storage
- **Real-time**: Azure SignalR Service

### Azure Services
| Service | Purpose |
|---------|---------|
| App Service | Backend API hosting |
| Static Web Apps | Frontend hosting |
| Cosmos DB | Patient/caregiver data |
| Blob Storage | Temporary audio files |
| SignalR Service | Real-time notifications |
| AD B2C | Authentication |
| Key Vault | Secrets management |
| Application Insights | Monitoring |

---

## 📁 Folder Structure

```
/speech-intent-app
├── /frontend
│   ├── /public
│   ├── /src
│   │   ├── /components
│   │   ├── /hooks
│   │   ├── /pages
│   │   ├── /services
│   │   ├── /context
│   │   └── /utils
│   ├── package.json
│   └── vite.config.js
├── /backend
│   ├── /routes
│   ├── /services
│   ├── /models
│   ├── /middleware
│   └── server.js
├── /infrastructure
│   └── /arm-templates (or Bicep)
├── .github
│   └── /workflows
└── README.md
```

---

## 🔌 API Endpoints Reference

```
POST   /api/auth/login
POST   /api/auth/register

GET    /api/patients/:id
POST   /api/patients
PUT    /api/patients/:id

POST   /api/audio/upload
POST   /api/intents/process
GET    /api/intents/history/:patientId
PUT    /api/intents/:id/verify

GET    /api/caregivers/:id/patients
POST   /api/caregivers/:id/acknowledge/:intentId

POST   /api/signalr/negotiate
```

---

## ⚡ Quick Start Commands

```bash
# Frontend
cd frontend
npm install
npm run dev

# Backend
cd backend
npm install
npm run dev

# Deploy (after setup)
az webapp up --name speech-intent-api --resource-group speech-intent-rg
az staticwebapp create --name speech-intent-web --resource-group speech-intent-rg
```

---

## 🤝 Coordination with ML Team

### What you provide to ML:
- Audio file format specification (WAV, 16kHz, mono)
- Blob Storage URL structure
- Expected response time requirements (<2 seconds)

### What ML provides to you:
- ML endpoint URL
- API key / authentication method
- Response format:
  ```json
  {
    "intent": "WATER",
    "confidence": 0.87,
    "alternatives": [
      {"intent": "HELP", "confidence": 0.08}
    ]
  }
  ```

---

## ✅ Definition of Done

- [ ] Patient can record audio and receive intent classification
- [ ] Verification flow works (confirm/reject)
- [ ] Caregiver receives real-time notifications
- [ ] Both interfaces are accessible and simple
- [ ] Application deployed and accessible
- [ ] ML integration complete and tested

---

## 📞 Daily Sync Points

| Day | Sync Topic |
|-----|------------|
| Day 1 | Confirm Azure setup, agree on audio format |
| Day 2 | Share API endpoint structure with ML |
| Day 3 | Review UI mockups together |
| Day 4 | Test mock ML response format |
| Day 5 | Begin integration testing |
| Day 6 | Full integration + bug fixes |
| Day 7 | Final demo preparation |

---

**Good luck! 🚀 Build something that truly helps people communicate.**
