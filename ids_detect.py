"""
AI Intrusion Detection System - Real-Time Detection Engine
Author: Uday | AI & CyberSecurity Engineer

Monitors live network traffic and classifies flows in real-time.
Integrates with ELK Stack for logging and alerting.
"""

import os
import json
import time
import random
import threading
import numpy as np
import joblib
from datetime import datetime
from collections import deque
from tensorflow.keras.models import load_model
from ids_model import extract_network_features, ATTACK_TYPES, SEQUENCE_LEN, N_FEATURES


# ── Config ─────────────────────────────────────────────────────────────────────
ALERT_THRESHOLD   = 0.75    # Confidence threshold to raise alert
MODEL_DIR         = "ids_models"
LOG_FILE          = "ids_alerts.json"


class RealTimeIDS:
    """
    Real-Time Intrusion Detection System.
    Maintains a sliding window of network flows per source IP
    and classifies sequences using the trained LSTM.
    """

    def __init__(self):
        self.model, self.scaler = self._load_models()
        # Per-IP sliding window: {ip: deque of feature vectors}
        self.flow_buffer: dict[str, deque] = {}
        self.alerts: list = []
        self.stats = {
            "total_flows": 0,
            "alerts_raised": 0,
            "by_type": {t: 0 for t in ATTACK_TYPES}
        }

    def _load_models(self):
        model_path = f"{MODEL_DIR}/best_model.keras"
        scaler_path = f"{MODEL_DIR}/scaler.pkl"

        if os.path.exists(model_path) and os.path.exists(scaler_path):
            print("[IDS] Loading trained LSTM model...")
            return load_model(model_path), joblib.load(scaler_path)
        else:
            print("[IDS] ⚠ Models not found — running in DEMO mode (random classification)")
            return None, None

    def ingest_flow(self, flow: dict) -> dict | None:
        """
        Ingest a single network flow record.
        Returns an alert dict if threat detected, else None.
        """
        src_ip = flow.get("src_ip", "0.0.0.0")
        features = extract_network_features(flow)
        self.stats["total_flows"] += 1

        # Maintain sliding window per source IP
        if src_ip not in self.flow_buffer:
            self.flow_buffer[src_ip] = deque(maxlen=SEQUENCE_LEN)
        self.flow_buffer[src_ip].append(features)

        # Only classify when we have a full sequence
        if len(self.flow_buffer[src_ip]) < SEQUENCE_LEN:
            return None

        return self._classify(src_ip, flow)

    def _classify(self, src_ip: str, latest_flow: dict) -> dict | None:
        """Run LSTM classification on the current sequence."""
        sequence = np.array(list(self.flow_buffer[src_ip]), dtype=np.float32)

        if self.model is None:
            # Demo mode: random classification weighted toward NORMAL
            probs = np.random.dirichlet([5, 1, 1, 0.5, 0.5, 0.5])
            pred_idx = np.argmax(probs)
        else:
            flat = sequence.reshape(-1, N_FEATURES)
            flat = self.scaler.transform(flat)
            seq_scaled = flat.reshape(1, SEQUENCE_LEN, N_FEATURES)
            probs = self.model.predict(seq_scaled, verbose=0)[0]
            pred_idx = np.argmax(probs)

        pred_label = ATTACK_TYPES[pred_idx]
        confidence = float(probs[pred_idx])

        # Only alert on non-normal traffic above threshold
        if pred_label != "NORMAL" and confidence >= ALERT_THRESHOLD:
            return self._raise_alert(src_ip, latest_flow, pred_label, confidence, probs)
        return None

    def _raise_alert(self, src_ip: str, flow: dict,
                     attack_type: str, confidence: float, probs: np.ndarray) -> dict:
        """Create, log, and return a threat alert."""
        self.stats["alerts_raised"] += 1
        self.stats["by_type"][attack_type] += 1

        severity = "CRITICAL" if confidence >= 0.9 else "HIGH" if confidence >= 0.8 else "MEDIUM"
        alert = {
            "alert_id":    f"IDS-{self.stats['alerts_raised']:05d}",
            "timestamp":   datetime.utcnow().isoformat() + "Z",
            "src_ip":      src_ip,
            "dst_ip":      flow.get("dst_ip", "N/A"),
            "dst_port":    flow.get("dst_port", 0),
            "attack_type": attack_type,
            "confidence":  round(confidence, 4),
            "severity":    severity,
            "probabilities": {ATTACK_TYPES[i]: round(float(p), 4) for i, p in enumerate(probs)},
            "recommended_action": self._get_action(attack_type, severity)
        }
        self.alerts.append(alert)
        self._log_alert(alert)
        self._print_alert(alert)
        return alert

    @staticmethod
    def _get_action(attack_type: str, severity: str) -> str:
        actions = {
            "PORT_SCAN":        "Block source IP; review firewall rules",
            "BRUTE_FORCE":      "Lock account; enforce MFA; block IP",
            "DOS":              "Rate-limit source; enable DDoS mitigation",
            "LATERAL_MOVEMENT": "Isolate affected host; trigger IR process",
            "EXFILTRATION":     "Block egress; alert CISO; preserve forensics"
        }
        return actions.get(attack_type, "Investigate and monitor")

    @staticmethod
    def _log_alert(alert: dict):
        """Append alert to JSONL log file."""
        with open(LOG_FILE, "a") as f:
            f.write(json.dumps(alert) + "\n")

    @staticmethod
    def _print_alert(alert: dict):
        sev_color = {"CRITICAL": "🔴", "HIGH": "🟠", "MEDIUM": "🟡"}.get(alert["severity"], "⚪")
        print(f"\n{sev_color} [{alert['timestamp']}] {alert['severity']} ALERT")
        print(f"   Alert ID:    {alert['alert_id']}")
        print(f"   Attack:      {alert['attack_type']}")
        print(f"   Source IP:   {alert['src_ip']}")
        print(f"   Confidence:  {alert['confidence']*100:.1f}%")
        print(f"   Action:      {alert['recommended_action']}")

    def get_summary(self) -> dict:
        return {
            "total_flows_analyzed": self.stats["total_flows"],
            "total_alerts":         self.stats["alerts_raised"],
            "alert_rate":           f"{self.stats['alerts_raised']/max(self.stats['total_flows'],1)*100:.2f}%",
            "by_attack_type":       self.stats["by_type"],
            "recent_alerts":        self.alerts[-10:]
        }


# ── Demo: Simulate Live Traffic ─────────────────────────────────────────────────
def simulate_live_traffic(ids: RealTimeIDS, n_flows: int = 200):
    """Simulate live network traffic ingestion for demo purposes."""
    print("\n[IDS] Starting live traffic simulation...")
    print(f"[IDS] Processing {n_flows} network flows...\n")

    ips = ["192.168.1." + str(i) for i in range(1, 11)]

    for i in range(n_flows):
        src_ip = random.choice(ips)
        attack = random.choices(
            ["NORMAL", "PORT_SCAN", "BRUTE_FORCE", "DOS"],
            weights=[70, 15, 10, 5]
        )[0]

        flow_templates = {
            "NORMAL":      {"duration": 50, "total_fwd_packets": 20, "syn_flag_count": 1},
            "PORT_SCAN":   {"duration": 0.1, "syn_flag_count": 30, "rst_flag_count": 25},
            "BRUTE_FORCE": {"duration": 2, "total_fwd_packets": 50, "fwd_iat_mean": 0.1},
            "DOS":         {"total_fwd_packets": 5000, "flow_pkts_per_sec": 50000},
        }

        flow = {
            "src_ip":   src_ip,
            "dst_ip":   "10.0.0.1",
            "dst_port": random.choice([22, 80, 443, 3389, 8080]),
            **flow_templates[attack]
        }

        ids.ingest_flow(flow)
        time.sleep(0.05)  # 50ms per flow

        if (i + 1) % 50 == 0:
            print(f"\n[IDS] Processed {i+1}/{n_flows} flows | Alerts: {ids.stats['alerts_raised']}")

    print("\n" + "="*55)
    print("DETECTION SUMMARY")
    print("="*55)
    summary = ids.get_summary()
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    ids = RealTimeIDS()
    simulate_live_traffic(ids, n_flows=200)
