"""
RansomGuard CSV Logger
Logs detection decisions to a CSV file — opens in LibreOffice Calc with no corruption issues
"""

import csv
import json
import os
from datetime import datetime

CSV_LOG   = "logs/ransomguard_decisions.csv"
JSONL_LOG = "logs/decisions.jsonl"

HEADERS = [
    "Timestamp", "File Name", "Verdict", "Risk Score",
    "ML Confidence", "Entropy", "Suspicious APIs", "Is Packed", "Reason"
]


def _ensure_csv():
    os.makedirs("logs", exist_ok=True)
    if not os.path.exists(CSV_LOG):
        with open(CSV_LOG, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(HEADERS)


def log_decision(decision_data: dict):
    _ensure_csv()
    row = [
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        decision_data.get("filename", "unknown"),
        decision_data.get("verdict", "ERROR"),
        round(decision_data.get("risk_score", 0), 3),
        round(decision_data.get("confidence", 0), 3),
        round(decision_data.get("entropy", 0), 3),
        decision_data.get("suspicious_apis", 0),
        "Yes" if decision_data.get("is_packed") else "No",
        decision_data.get("reason", ""),
    ]
    with open(CSV_LOG, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(row)


def import_from_jsonl():
    if not os.path.exists(JSONL_LOG):
        print(f"No {JSONL_LOG} found.")
        return 0
    _ensure_csv()
    count = 0
    with open(JSONL_LOG, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                log_decision({
                    "filename":        entry.get("filename") or entry.get("file", "unknown"),
                    "verdict":         entry.get("action") or entry.get("verdict", "ERROR"),
                    "risk_score":      entry.get("risk_score", 0),
                    "confidence":      entry.get("confidence", 0),
                    "entropy":         entry.get("entropy", 0),
                    "suspicious_apis": entry.get("suspicious_apis", 0),
                    "is_packed":       entry.get("is_packed", False),
                    "reason":          entry.get("reason", ""),
                })
                count += 1
            except json.JSONDecodeError:
                continue
    print(f"Imported {count} decisions -> {CSV_LOG}")
    return count


if __name__ == "__main__":
    print("RansomGuard CSV Logger")
    print("=" * 40)
    old_xlsx = "logs/ransomguard_decisions.xlsx"
    if os.path.exists(old_xlsx):
        os.remove(old_xlsx)
        print("Removed old corrupted .xlsx file")
    imported = import_from_jsonl()
    if imported == 0:
        _ensure_csv()
        print(f"Created blank CSV: {CSV_LOG}")
    print("Done.")
    print(f"\nOpen with: libreoffice --calc {CSV_LOG}")
