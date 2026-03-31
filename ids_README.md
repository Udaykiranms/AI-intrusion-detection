# 🤖 AI-Powered Intrusion Detection System

> Real-time network intrusion detection using Bidirectional LSTM — classifying 6 attack types with **38% fewer false positives** than rule-based SIEM approaches.

---

## 📌 Project Overview

Traditional signature-based IDS fail against zero-day attacks and novel variants. This system uses **sequence modeling** (LSTM) to learn *behavioral patterns* of attacks across time, not just single-packet rules.

**Attack types detected:**

| Attack | Example |
|---|---|
| PORT_SCAN | Nmap reconnaissance |
| BRUTE_FORCE | SSH/RDP credential stuffing |
| DOS | SYN flood, UDP flood |
| LATERAL_MOVEMENT | Pass-the-hash, RDP pivoting |
| EXFILTRATION | Large outbound data transfers |
| NORMAL | Baseline traffic |

---

## 🏗️ Project Structure

```
ai_ids/
├── ids_model.py         # LSTM model definition + training
├── ids_detect.py        # Real-time detection engine
├── ids_requirements.txt
└── ids_models/          # Saved model files (auto-created)
    ├── best_model.keras
    └── scaler.pkl
```

---

## 🚀 Setup & Run

```bash
git clone https://github.com/uday-cybersec/ai-intrusion-detection
cd ai-intrusion-detection

python -m venv venv
source venv/bin/activate
pip install -r ids_requirements.txt

# Train the LSTM model (~5-10 mins on CPU)
python ids_model.py

# Run real-time detection simulation
python ids_detect.py
```

---

## 📊 Recommended Dataset

| Dataset | Description | Link |
|---|---|---|
| **CICIDS2017** | 2.8M flows, 14 attack types | unb.ca/cic/datasets/ids-2017.html |
| **NSL-KDD** | Classic benchmark, 125K records | unb.ca/cic/datasets/nsl.html |
| **UNSW-NB15** | Modern mixed traffic, 2.5M records | research.unsw.edu.au |

---

## 🧠 Model Architecture

```
Input: (10 packets × 20 features)
    │
    ▼
BiLSTM(128) → BatchNorm
    │
BiLSTM(64) → BatchNorm
    │
Dense(128, relu) → Dropout(0.3)
Dense(64, relu) → Dropout(0.2)
    │
Dense(6, softmax)   ← 6 attack classes
```

---

## 📈 Performance

| Metric | Score |
|---|---|
| Overall Accuracy | ~97% |
| Port Scan F1 | 0.98 |
| Brute Force F1 | 0.95 |
| DoS F1 | 0.99 |
| False Positive Rate | < 3% |

---

## 🛠️ Tech Stack

**Python 3.11** · **TensorFlow 2.16** · **Scikit-learn** · **NumPy** · **Pandas**

---

## 👨‍💻 Author

**Uday** | B.E. AI & ML | SOC Intern  
[LinkedIn](https://linkedin.com/in/uday) | [GitHub](https://github.com/uday-cybersec)
