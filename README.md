# 🛡️ AI-Powered Behavioral Anomaly Detection for Cybersecurity
### Honeywell Hackathon Project — Real-Time Sequence-Aware Threat & Intrusion Engine

[![FastAPI](https://img.shields.io/badge/Backend-FastAPI_0.100%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![React + Vite](https://img.shields.io/badge/Frontend-React%2018%20%7C%20Vite-61DAFB?logo=react&logoColor=black)](https://vitejs.dev/)
[![PyTorch](https://img.shields.io/badge/Deep%20Learning-PyTorch%20LSTM-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Scikit-Learn](https://img.shields.io/badge/ML%20Baseline-Scikit--Learn-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Google Gemini GenAI](https://img.shields.io/badge/Explainability-Gemini%202.5%20Flash-4285F4?logo=google&logoColor=white)](https://ai.google.dev/)

---

## 📌 Project Overview
Traditional signature-based cybersecurity (fixed rules, IOC blocklists, known malware hashes) fails against novel zero-day intrusions, insider threat escalation, and subtle low-and-slow exfiltration.

Our solution implements an **AI-Powered Behavioral Anomaly Detection System** designed to learn what "normal" access and interaction behavior looks like for users, service accounts, and edge devices across industrial and enterprise infrastructure. When access deviations arise—whether targeting cloud servers, industrial edge gateways, POS terminals, or internal networks—the system detects the intrusion in real-time, classifies the precise threat taxonomy, calculates mathematical feature attributions, and utilizes **Google Gemini GenAI** to generate actionable remediation steps for SOC analysts.

---

## 🌟 Key Architecture & Honeywell Deliverables

| Deliverable & Criteria | Technical Implementation in Project |
|---|---|
| **1. Synthetic Data Generator** | Custom engine ([`data_generator.py`](file:///c:/Users/gupta/OneDrive/Desktop/honneywell%20sanchit/backend/data_generator.py)) producing **10,000 synthetic logs** adhering to Honeywell's recommended schema (`entity_id`, `entity_type`, `geo_location`, `auth_method`, `command_sequence`, `device_fingerprint`, etc.). |
| **2. Extreme Class Imbalance** | Engineered with exactly **2.5% anomaly contamination (250 intrusions out of 10,000 events)**, accurately mimicking real-world SOC noise ratios where true attacks are scarce. |
| **3. Multi-Model Baseline Engine** | Unsupervised baseline modeling offering instantaneous switching between **Isolation Forest**, **One-Class SVM**, and **Local Outlier Factor (LOF)** in [`ml_engine.py`](file:///c:/Users/gupta/OneDrive/Desktop/honneywell%20sanchit/backend/ml_engine.py). |
| **4. Sequence-Aware Deep Learning** | Features a state-of-the-art **PyTorch LSTM Autoencoder** that tracks temporal sequential event windows ($N=10$) per entity to catch anomalies across time rather than static snapshots. |
| **5. Attack Taxonomy Classification** | Automatically categorizes detected threats into **7 injected anomaly patterns**: *Brute Force, Impossible Travel, Credential Stuffing, Lateral Movement, Device Spoofing, Low-and-Slow Exfiltration,* and *Insider Drift*. |
| **6. Dual-Layer Explainability** | Provides quantitative contributing feature weights (e.g., *70% geo-distance anomaly, 25% authentication failure velocity*) coupled with **Gemini 2.5 Flash** generating readable root-cause summaries and 3 immediate SOC defensive commands. |
| **7. Concept Drift & Cold-Start Adaptation** | • **Concept Drift**: SOC analysts can approve legitimate user behavioral changes via interactive **"Retrain Baseline"** triggers.<br>• **Cold-Start Problem**: Dedicated heuristic safety guards evaluate brand-new entities with $<5$ historical interactions before transitioning them to ML scoring models. |
| **8. Real-Time SOC UI Dashboard** | Modern dark-mode **React + Vite** dashboard featuring interactive live threat streaming, anomaly filtering, custom log injection, and attack simulation buttons. |

---

## 🚀 Step-by-Step Instructions for Evaluators

Follow these concise instructions to launch both the ML backend and interactive UI dashboard locally in under 2 minutes.

### 📋 Prerequisites
* **Python 3.10+** installed on your system.
* **Node.js (18+ or 20+)** and `npm` installed.
* A terminal interface (PowerShell, Terminal, or bash).
* **Google Gemini API Key** *(Optional, for live GenAI explainability and SOC remediation generation)*.

---

### 🖥️ Step 1: Run the Backend (FastAPI & ML Engine)
The backend loads the synthetic access event stream, pre-trains all 4 ML engines (Isolation Forest, One-Class SVM, LOF, and PyTorch LSTM), and starts the REST API.

1. **Open a terminal and navigate into the `backend` folder**:
   ```bash
   cd backend
   ```

2. **Create and activate a Python Virtual Environment** *(Recommended)*:
   * **Windows (PowerShell)**:
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   * **macOS / Linux**:
     ```bash
     python -m venv .venv
     source .venv/bin/activate
     ```

3. **Install all required dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure your Gemini API Key**:
   Create a `.env` file inside the `backend/` folder and add your Google Gemini API key:
   ```env
   GEMINI_API_KEY="your_gemini_api_key_here"
   ```
   *(Note: If no API key is provided, the system will seamlessly fall back to local high-fidelity SOC explanations).*

5. **Launch the backend server**:
   ```bash
   python main.py
   ```
   * *Note*: On first launch, the system automatically generates `10,000` synthetic events, fits the machine learning baselines, pre-trains the deep learning PyTorch LSTM autoencoder, and caches all evaluation scores for ultra-smooth UI switching!
   * You will see: `INFO: Uvicorn running on http://127.0.0.1:8000`. Keep this terminal running!

---

### 🌐 Step 2: Run the Frontend (React + Vite SOC Dashboard)
Open a **new, second terminal window** while the backend continues running in your first terminal.

1. **Navigate into the `frontend` directory**:
   ```bash
   cd frontend
   ```

2. **Install Node dependencies**:
   ```bash
   npm install
   ```

3. **Start the local Vite dev server**:
   ```bash
   npm run dev
   ```

4. **Open the App in Your Browser**:
   * Navigate to the URL shown in your terminal (typically **`http://localhost:5173`** or **`http://127.0.0.1:5173`**).

---

## 🔬 Evaluator Guide — How to Test the Capabilities

Once both the backend and frontend are active, here is an interactive walkthrough of features to evaluate:

### 1. Instant ML Engine Comparison & Evaluation Metrics
* At the top right of the dashboard, use the **ML Engine Switcher** to flip between:
  * **Isolation Forest (Default Baseline)** (~99.28% accuracy, high precision)
  * **One-Class SVM** (Non-linear RBF boundary enclosure)
  * **Local Outlier Factor (LOF)** (Local density deviation)
  * **LSTM Autoencoder (Sequence-Aware Deep Learning)** (Tracks sequential window reconstruction errors)
* Click the **`ML Evaluation Metrics`** tab to inspect empirical precision, recall, F1 scores, ROC curves, and class imbalance performance comparisons.

### 2. Live Threat Feed & Dual-Layer Explainability
* On the **`Live Threat Feed`** tab, observe incoming stream events ranked by risk score.
* Check the **`Anomalies Only`** toggle to filter out normal baseline noise (97.5% benign) and display only confirmed intrusions.
* **Click on any event row** to open the side drawer and test **Explainability & Usability**:
  * Examine the visual percentage bars showing exact feature attributions (why the model flagged it: e.g., geo-velocity vs. failed logins).
  * Read the AI-generated natural language summary and 3 actionable mitigation steps powered by Google Gemini GenAI / heuristics.

### 3. Interactive Attack Simulator (Testing Real-time Detection)
* In the header section under **`Attack Simulator (7 Injected Taxonomies)`**, click any of the live attack buttons:
  * **`+ Inject Brute Force`**, **`+ Inject Imp. Travel`**, **`+ Inject Cred Stuffing`**, **`+ Inject Lateral Mov.`**, **`+ Inject Dev Spoofing`**, or **`+ Inject Low & Slow Exfil`**.
* Notice how the AI ensemble instantly traps the incoming injected anomaly in near real-time, highlights the risk score ($>90\%$), and correctly tags the exact attack taxonomy category!

### 4. Solving Concept Drift & The Cold-Start Problem
* **Testing Concept Drift**: Click the **`+ Inject Insider Drift`** button. Open the corresponding flagged event in the entity detail drawer and click **`Retrain Baseline (Handle Drift)`**. Watch how the system dynamically adjusts the entity's normalized habitual threshold so future interactions are acknowledged as benign rather than causing repetitive false positive alerts.
* **Testing Cold-Start**: Open the **`Custom Telemetry Injector`** tab. Enter a completely un-profiled, newly generated `entity_id` with zero historical log trails and inject an anomalous event. The engine switches automatically to its fallback **Cold-Start Heuristic Evaluator**, utilizing privileged resource access gates and velocity checks until 5 historical behaviors are accumulated!

---

## 📁 Project Structure
```text
├── README.md                 # Primary documentation & setup instructions (You are here)
├── PRESENTATION_GUIDE.md     # Presentation slides blueprint & architecture justifications
├── PROJECT_REPORT.md         # Full empirical evaluation & anomaly methodology report
├── backend/
│   ├── main.py               # FastAPI server, live SSE streaming endpoints & startup pipeline
│   ├── ml_engine.py          # Isolation Forest, One-Class SVM, LOF, and PyTorch LSTM Autoencoder
│   ├── data_generator.py     # Honeywell-compliant 10k log generator & attack pattern injector
│   ├── explainability.py     # Google Gemini GenAI attribution & SOC remediation layer
│   └── requirements.txt      # Python backend package dependencies
└── frontend/
    ├── package.json          # Node dependencies and npm startup scripts
    ├── vite.config.js        # Vite bundling & server config
    ├── tailwind.config.js    # Styling design system tokens & animations
    └── src/
        ├── App.jsx           # Main analyst interactive SOC dashboard & state manager
        ├── App.css           # Custom UI transitions and component layout rules
        └── index.css         # Modern dark-mode design foundation
```
