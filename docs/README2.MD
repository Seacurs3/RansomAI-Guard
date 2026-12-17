# RansomGuard Email Shield
### A University Research Project for NC Innovation Grant Funding

A practical, demonstrable system for pre-execution ransomware detection integrated with email systems, suitable for undergraduate researchers.

---

## Phase 1: Architecture Design (Weeks 1–2)

### System Overview

RansomGuard Email Shield intercepts incoming email attachments before they reach end users, runs them through a multi-layer static analysis pipeline, and uses a machine learning classifier to determine whether a file poses a ransomware threat. Based on a risk score, the system either delivers, flags, quarantines, or blocks the attachment.

### Technology Stack (All Open Source)

**Backend:** Python 3.9+ serves as the primary language, with Flask or FastAPI providing the web framework and PostgreSQL handling logs and alerts.

**Email Integration:** Python's `imaplib` library handles Gmail and IMAP connections, the Microsoft Graph API covers Outlook and Exchange, and Postfix can be used for local mail server testing.

**Analysis Tools:** YARA handles pattern matching, `pefile` performs PE file structure analysis, `ssdeep` enables fuzzy hashing, Scikit-learn powers the machine learning models, and the VirusTotal API is available as an optional enhancement.

**Sandboxing (Optional):** Cuckoo Sandbox provides lightweight isolated execution, with Docker available for container-based isolation.

**Frontend:** A monitoring dashboard built in React.js or plain HTML/CSS/JavaScript.

---

## Phase 2: Step-by-Step Implementation

### Step 1: Development Environment Setup (Week 1)

Set up the project directory, configure a Python virtual environment, install all core dependencies, and scaffold the folder structure. The environment setup establishes the foundation for all subsequent modules.

### Project File Structure

```
ransomguard-email-shield/
│
├── app.py                      # Main Flask application
├── config.py                   # Configuration settings
├── requirements.txt            # Python dependencies
│
├── modules/
│   ├── email_connector.py      # Email server connection
│   ├── attachment_extractor.py # Extract email attachments
│   ├── static_analyzer.py      # Pre-execution analysis
│   ├── ml_classifier.py        # ML model for detection
│   ├── decision_engine.py      # Block/allow logic
│   └── logger.py               # Logging system
│
├── models/
│   ├── train_model.py          # ML model training script
│   └── ransomware_classifier.pkl  # Trained model
│
├── datasets/
│   ├── benign_samples/         # Legitimate files
│   └── ransomware_samples/     # Malware samples (handle carefully)
│
├── static/                     # Frontend assets
├── templates/                  # HTML templates
├── logs/                       # System logs
└── quarantine/                 # Quarantined files
```

### Step 2: Email Connector Module (Week 2)

**File:** `modules/email_connector.py`

This module establishes and manages connections to email servers via IMAP. It authenticates with the mail provider, monitors the inbox for new messages, retrieves unread emails, and passes them downstream for attachment extraction. It should support both Gmail and Outlook configurations with graceful error handling and reconnection logic.

### Step 3: Attachment Extractor (Week 2)

**File:** `modules/attachment_extractor.py`

This module parses raw email message objects and extracts any file attachments. It identifies file types using magic bytes, saves attachments to a temporary staging area, and returns structured metadata (filename, size, MIME type, file path) for each attachment found. It should handle multi-part MIME messages and nested archive formats.

### Step 4: Static Analyzer (Weeks 3–4)

**File:** `modules/static_analyzer.py`

This module performs all analysis without executing the file. It calculates Shannon entropy to detect encrypted or packed payloads, parses PE headers to extract imported API calls and section characteristics, scans string content for suspicious indicators (registry keys, file extension lists, ransom-note keywords), and runs YARA rules against the binary. Each check produces a sub-score that feeds into the overall risk assessment.

### Step 5: Machine Learning Classifier (Weeks 4–5)

**File:** `models/train_model.py`

This module trains a Random Forest classifier on a labeled dataset of benign and ransomware PE files. Features include entropy values, PE section counts, imported API frequency vectors, and string-based indicators. The trained model is serialized and saved for use at inference time. Target accuracy is approximately 95% on the held-out test set. This file is the training pipeline; the saved model artifact (`ransomware_classifier.pkl`) is what the live system loads.

### Step 6: Decision Engine (Week 5)

**File:** `modules/decision_engine.py`

This module aggregates scores from the static analyzer and ML classifier into a unified risk score. It applies a four-tier action policy: **Deliver** (low risk), **Flag** (moderate risk — deliver with warning), **Quarantine** (high risk — hold for review), or **Block** (critical risk — reject and alert). Thresholds for each tier are configurable in `config.py`.

### Step 7: Main Application (Week 6)

**File:** `app.py`

This is the Flask application entry point. It wires all modules together, exposes a RESTful API for the dashboard, manages the email polling loop, and handles the full attachment processing pipeline from retrieval through final action. It also serves the web dashboard and provides endpoints for reviewing quarantined files and system statistics.

### Step 8: Web Dashboard (Week 6)

**File:** `templates/dashboard.html`

A browser-based monitoring interface displaying real-time detection statistics, a log of recent attachment decisions, quarantine queue management, and system health indicators. Built with HTML, CSS, and JavaScript; communicates with the Flask backend via REST API calls.

---

## Phase 3: Demonstration & Grant Proposal

### Key Talking Points for NC Innovation Grant Funders

**1. Problem Statement**

Small businesses lose an average of $100,000 or more per ransomware incident. Roughly 60% of affected small businesses close within six months of an attack. Current enterprise-grade endpoint protection tools are priced between $50 and $200 per endpoint per year — out of reach for most small organizations.

**2. The Solution**

RansomGuard provides pre-execution detection at the email gateway, stopping ransomware before it ever reaches a user's machine. It uses AI-powered static analysis and machine learning to make decisions in real time, at an estimated deployment cost of $5–10 per endpoint per year, built entirely on an auditable open-source foundation.

**3. Technical Innovation**

The system combines a static analysis engine with a machine learning classifier in a hybrid ensemble approach, minimizing false positives while maintaining high detection rates. It integrates directly with existing email infrastructure and is lightweight enough to run on commodity hardware.

**4. Market Fit**

The primary target is 500+ North Carolina small businesses and local government agencies. The system integrates with Gmail, Outlook, and Exchange — the most common email platforms in that market — and is designed with a cloud-native architecture for straightforward scalability.

**5. Academic Research Foundation**

The project is grounded in peer-reviewed research from USENIX and NDSS. It provides meaningful undergraduate research participation, contributing directly to workforce development in cybersecurity, and produces open-source artifacts that benefit the broader security community.

---

## 8-Week Implementation Plan

| Weeks | Milestone |
|-------|-----------|
| 1–2 | Development environment setup + email integration |
| 3–4 | Static analysis engine |
| 4–5 | Machine learning model training |
| 6 | Full integration + web dashboard |
| 7 | Testing with safe sample files |
| 8 | Documentation + demo video production |

---

## Resources for Students

**Datasets (Safe Samples)**

- MalwareBazaar — https://bazaar.abuse.ch/browse/
- VirusShare — https://virusshare.com/
- Ember Dataset — https://github.com/elastic/ember (pre-extracted PE features)

**Testing Approach**

Use the EICAR test file as a harmless malware simulator. Create synthetic ransomware-like files using high-entropy ZIP archives. Test macro-enabled documents sourced from safe, controlled environments.

---

## GitHub Repository Structure

```
RansomGuard-Email-Shield/
├── README.md           # Project overview (mention NC Innovation Grant)
├── ARCHITECTURE.md     # System design documentation
├── docs/               # Full user and developer documentation
├── src/                # All source code
├── models/             # Trained ML models
├── tests/              # Unit and integration tests
└── demo/               # Screenshots and demo video
```

---

## Deliverables Summary

The complete prototype includes six core detection modules in Python, a Flask web application with a RESTful API, an interactive monitoring dashboard, an ML model training pipeline, automated setup scripts for Linux, Mac, and Windows, comprehensive documentation (README, Quick Start guide, Architecture overview), a test file generator for safe demonstrations, and a centralized configuration system.

Documentation files included with the project: `PROJECT_SUMMARY.md`, `README.md`, `docs/QUICKSTART.md`, and `docs/ARCHITECTURE.md`, with inline comments throughout all source files.

The system is intentionally designed to be extensible so undergraduate researchers can add new file type analyzers, improve ML models, enhance the dashboard UI, integrate additional email providers, implement sandboxed execution, add custom YARA rules, or migrate to cloud deployment.
