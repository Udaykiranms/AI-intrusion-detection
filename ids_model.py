"""
AI-Powered Intrusion Detection System - LSTM Model
Detects network intrusions using sequence-based deep learning.
Author: Uday | AI & CyberSecurity Engineer

Attack types detected:
  - Port Scanning (Reconnaissance)
  - Brute Force (Credential Attacks)
  - DoS / DDoS (Availability Attacks)
  - Lateral Movement (Post-Compromise)
  - Data Exfiltration
  - Normal Traffic
"""

import os
import numpy as np
import pandas as pd
import joblib
import json

import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight


# ── Config ─────────────────────────────────────────────────────────────────────
SEQUENCE_LEN = 10       # Number of packets per sequence
N_FEATURES   = 20       # Features per packet/flow
BATCH_SIZE   = 256
EPOCHS       = 50
MODEL_DIR    = "ids_models"

ATTACK_TYPES = ["NORMAL", "PORT_SCAN", "BRUTE_FORCE", "DOS", "LATERAL_MOVEMENT", "EXFILTRATION"]


# ── Feature Engineering ─────────────────────────────────────────────────────────
def extract_network_features(packet_flow: dict) -> list:
    """
    Extract 20 statistical features from a network flow record.
    Compatible with CICFlowMeter and NSL-KDD format.

    Public datasets:
      - CICIDS2017: https://www.unb.ca/cic/datasets/ids-2017.html
      - NSL-KDD:    https://www.unb.ca/cic/datasets/nsl.html
      - UNSW-NB15:  https://research.unsw.edu.au/projects/unsw-nb15-dataset
    """
    return [
        packet_flow.get("duration", 0),             # Flow duration
        packet_flow.get("total_fwd_packets", 0),     # Forward packet count
        packet_flow.get("total_bwd_packets", 0),     # Backward packet count
        packet_flow.get("total_fwd_bytes", 0),       # Forward bytes
        packet_flow.get("total_bwd_bytes", 0),       # Backward bytes
        packet_flow.get("fwd_pkt_len_mean", 0),      # Mean forward packet length
        packet_flow.get("bwd_pkt_len_mean", 0),      # Mean backward packet length
        packet_flow.get("flow_bytes_per_sec", 0),    # Bytes per second
        packet_flow.get("flow_pkts_per_sec", 0),     # Packets per second
        packet_flow.get("fwd_iat_mean", 0),          # Forward inter-arrival time mean
        packet_flow.get("bwd_iat_mean", 0),          # Backward inter-arrival time mean
        packet_flow.get("fwd_psh_flags", 0),         # PSH flags
        packet_flow.get("fwd_urg_flags", 0),         # URG flags
        packet_flow.get("fin_flag_count", 0),        # FIN flag count
        packet_flow.get("syn_flag_count", 0),        # SYN flag count (high = scan)
        packet_flow.get("rst_flag_count", 0),        # RST flag count
        packet_flow.get("ack_flag_count", 0),        # ACK flag count
        packet_flow.get("avg_packet_size", 0),       # Average packet size
        packet_flow.get("active_mean", 0),           # Active flow time mean
        packet_flow.get("idle_mean", 0),             # Idle time mean
    ]


# ── Synthetic Dataset ───────────────────────────────────────────────────────────
def generate_synthetic_dataset(n_samples: int = 50000) -> tuple:
    """
    Generate synthetic network flow data for demo/testing.
    Replace with CICIDS2017 for real training.
    """
    np.random.seed(42)
    X_all, y_all = [], []

    per_class = n_samples // len(ATTACK_TYPES)

    for label_idx, attack in enumerate(ATTACK_TYPES):
        for _ in range(per_class):
            seq = []
            for t in range(SEQUENCE_LEN):
                if attack == "NORMAL":
                    flow = {
                        "duration": np.random.exponential(50),
                        "total_fwd_packets": np.random.randint(1, 50),
                        "total_bwd_packets": np.random.randint(1, 40),
                        "total_fwd_bytes": np.random.randint(100, 50000),
                        "syn_flag_count": np.random.randint(0, 2),
                        "flow_bytes_per_sec": np.random.exponential(1000),
                        "flow_pkts_per_sec": np.random.exponential(10),
                    }
                elif attack == "PORT_SCAN":
                    flow = {
                        "duration": np.random.uniform(0, 1),        # Very short
                        "total_fwd_packets": np.random.randint(1, 3),  # Few packets
                        "syn_flag_count": np.random.randint(5, 50),  # Many SYNs
                        "rst_flag_count": np.random.randint(3, 30),
                        "flow_pkts_per_sec": np.random.uniform(100, 1000),
                    }
                elif attack == "BRUTE_FORCE":
                    flow = {
                        "duration": np.random.uniform(0.5, 5),
                        "total_fwd_packets": np.random.randint(10, 100),
                        "syn_flag_count": np.random.randint(1, 5),
                        "fin_flag_count": np.random.randint(1, 5),
                        "flow_bytes_per_sec": np.random.uniform(500, 5000),
                        "fwd_iat_mean": np.random.uniform(0.01, 0.5),  # Rapid attempts
                    }
                elif attack == "DOS":
                    flow = {
                        "total_fwd_packets": np.random.randint(500, 10000),  # Massive volume
                        "flow_pkts_per_sec": np.random.uniform(1000, 100000),
                        "flow_bytes_per_sec": np.random.uniform(100000, 10000000),
                        "syn_flag_count": np.random.randint(100, 5000),
                        "fwd_iat_mean": np.random.uniform(0, 0.001),  # Near zero delay
                    }
                elif attack == "LATERAL_MOVEMENT":
                    flow = {
                        "duration": np.random.uniform(10, 300),
                        "total_fwd_packets": np.random.randint(5, 30),
                        "total_fwd_bytes": np.random.randint(200, 5000),  # Small, stealthy
                        "fwd_urg_flags": np.random.randint(0, 3),
                        "flow_bytes_per_sec": np.random.uniform(10, 500),
                    }
                else:  # EXFILTRATION
                    flow = {
                        "duration": np.random.uniform(30, 600),
                        "total_fwd_bytes": np.random.randint(1000000, 100000000),  # Large upload
                        "total_bwd_bytes": np.random.randint(100, 1000),            # Small response
                        "flow_bytes_per_sec": np.random.uniform(10000, 1000000),
                        "idle_mean": np.random.uniform(1, 10),
                    }

                seq.append(extract_network_features(flow))
            X_all.append(seq)
            y_all.append(label_idx)

    return np.array(X_all, dtype=np.float32), np.array(y_all, dtype=np.int32)


# ── LSTM Model ──────────────────────────────────────────────────────────────────
def build_lstm_model(n_classes: int) -> tf.keras.Model:
    """
    Bidirectional LSTM for network traffic sequence classification.
    Input shape: (SEQUENCE_LEN, N_FEATURES)
    """
    model = Sequential([
        # First LSTM layer — capture short-term patterns
        tf.keras.layers.Bidirectional(
            LSTM(128, return_sequences=True, dropout=0.2, recurrent_dropout=0.1),
            input_shape=(SEQUENCE_LEN, N_FEATURES)
        ),
        BatchNormalization(),

        # Second LSTM layer — capture long-term dependencies
        tf.keras.layers.Bidirectional(
            LSTM(64, return_sequences=False, dropout=0.2)
        ),
        BatchNormalization(),

        # Dense classification head
        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dropout(0.2),
        Dense(n_classes, activation='softmax')
    ])

    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


# ── Training ────────────────────────────────────────────────────────────────────
def train():
    os.makedirs(MODEL_DIR, exist_ok=True)
    print("=" * 55)
    print("AI INTRUSION DETECTION SYSTEM — LSTM TRAINING")
    print("=" * 55)

    print("[+] Generating dataset...")
    X, y = generate_synthetic_dataset(n_samples=60000)
    print(f"    Shape: X={X.shape}, y={y.shape}")
    print(f"    Classes: {dict(zip(ATTACK_TYPES, np.bincount(y)))}")

    # Normalize across features
    shape = X.shape
    X_flat = X.reshape(-1, N_FEATURES)
    scaler = StandardScaler()
    X_flat = scaler.fit_transform(X_flat)
    X = X_flat.reshape(shape)
    joblib.dump(scaler, f"{MODEL_DIR}/scaler.pkl")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Class weights for imbalanced data
    class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    class_weight_dict = dict(enumerate(class_weights))

    model = build_lstm_model(n_classes=len(ATTACK_TYPES))
    model.summary()

    callbacks = [
        EarlyStopping(patience=5, restore_best_weights=True, monitor='val_accuracy'),
        ModelCheckpoint(f"{MODEL_DIR}/best_model.keras", save_best_only=True),
        ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-6)
    ]

    print("\n[+] Training LSTM model...")
    history = model.fit(
        X_train, y_train,
        epochs=EPOCHS, batch_size=BATCH_SIZE,
        validation_split=0.15,
        class_weight=class_weight_dict,
        callbacks=callbacks, verbose=1
    )

    # Evaluate
    print("\n[+] Evaluating on test set...")
    y_pred = np.argmax(model.predict(X_test), axis=1)
    print(classification_report(y_test, y_pred, target_names=ATTACK_TYPES))

    acc = np.mean(y_pred == y_test)
    meta = {
        "accuracy": float(acc),
        "attack_types": ATTACK_TYPES,
        "sequence_len": SEQUENCE_LEN,
        "n_features": N_FEATURES,
    }
    with open(f"{MODEL_DIR}/metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n[✓] Model saved to ./{MODEL_DIR}/best_model.keras")
    print(f"[✓] Accuracy: {acc:.4f}")


if __name__ == "__main__":
    train()
