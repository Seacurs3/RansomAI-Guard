# RansomGuard Email Gateway

A research project of The University of North Carolina Wilmington.

Pre-execution ransomware shield for SMTP. Intercepts every inbound email,
extracts each attachment, runs a static-analysis + ML pipeline against it, and
either delivers, quarantines, or rejects the message.

The gateway lives in **`EmailGatewayMain.py`** and bundles two services into a
single process:

| Service       | Port              | Purpose                                       |
|---------------|-------------------|-----------------------------------------------|
| SMTP listener | `0.0.0.0:25`      | Receives mail, walks MIME parts, intercepts attachments |
| Flask Brain   | `127.0.0.1:5000`  | Scan API + live dashboard (routes below)      |

Both services start together from a single `python EmailGatewayMain.py`. There
are no command-line flags - ports are set via `RG_API_PORT` / the constants at
the top of `EmailGatewayMain.py`.

Flask routes:

| Route               | Method | Purpose                                        |
|---------------------|--------|------------------------------------------------|
| `/`                 | GET    | Live dashboard (`templates/live.html`)         |
| `/api/feed`         | GET    | JSON snapshot of recent gateway events         |
| `/events`           | GET    | Server-sent event stream powering the dashboard |
| `/api/direct-scan`  | POST   | Scan one uploaded file (`file=@...`)           |

Pipeline per attachment:

1. **Static analysis** - `modules/static_analyzer.py` computes entropy, hashes,
   MIME type, and suspicious-string counts for every file, plus PE header and
   suspicious-API analysis for `.exe` / `.dll` / `.sys` / `.scr`.
2. **Feature extraction** - for those same PE extensions only, a 2,568-dim
   EMBER2024 thrember vector is extracted. Non-PE attachments get no vector and
   therefore **skip the ML stage entirely**, scoring on static heuristics alone.
3. **ML classifier** - CatBoost on the 2,568-dim vector
   (`models/catboost_classifier.cbm`, ~98% accuracy, ~304k samples/sec).
4. **Decision engine** - `modules/decision_engine.py` computes a weighted risk
   score (ML 35%, entropy 15%, packing 15%, suspicious APIs 15%, extension 10%,
   strings 5%, size anomaly 5%) and maps it to
   `BLOCK | QUARANTINE | WARN | ALLOW` via the `config.py` thresholds.
   **Critical indicators override those thresholds** and force `BLOCK`
   regardless of score: entropy > 7.8, a packed executable with > 8 suspicious
   APIs, or ML malware probability > 0.95.
5. **Audit log** - `excel_logger.py` appends a CSV row to
   `logs/ransomguard_decisions.csv`; full JSON traces go to
   `logs/decisions.jsonl`.

> **Not implemented:** earlier revisions of this README described a
> threat-intel hash-lookup stage (MalwareBazaar / CIRCL HASHLOOKUP) between
> static analysis and the classifier. That code is not present. The
> `ti_known_malware` short-circuit in `EmailGatewayMain.py` is dead - nothing
> ever sets those keys - and `THREAT_INTEL_TIMEOUT` is unused. Verdicts today
> come from static heuristics plus CatBoost only, so **known-malware hashes
> such as EICAR are not detected by signature**.

---

## 1. Prerequisites

* Linux (tested on Ubuntu / Debian / Kali)
* Python 3.8+
* `sudo` access for `apt` system libs during install. Port 25 at runtime
  may also need `sudo` / `setcap` depending on your kernel - see section 3.
* ~1 GB free disk for the gateway-only install, ~5 GB for the full install

## 2. Installation

Two installers ship with the project. Pick the one that matches what you
plan to do:

| Installer            | venv size | Use when                                                      |
|----------------------|-----------|---------------------------------------------------------------|
| `./setup_gateway.sh` | ~800 MB   | You only want to **run the gateway** with the shipped model   |
| `./setup.sh`         | ~3-4 GB   | You also want to **retrain or run the experiments** (see `README_STATIC_CLASSIFIER.md`) |

### 2a. Gateway-only (recommended)

```bash
cd RansomAI-Guard-main
./setup_gateway.sh
```

`setup_gateway.sh` is idempotent and:

* creates `venv/` if missing and activates it,
* installs `python3-venv` and `libmagic1` (with `sudo apt`),
* installs only the Python packages `EmailGatewayMain.py` actually imports
  (Flask, aiosmtpd, scikit-learn, catboost, pefile, python-magic, numpy,
  pandas, joblib, openpyxl, requests, Werkzeug, email-validator,
  python-dateutil),
* skips the training stack (LightGBM, XGBoost, Optuna, SHAP, matplotlib,
  thrember + the signify/oscrypto patches, pyarrow, huggingface_hub,
  datasets) - saves several GB of disk,
* uses `pip install --no-cache-dir` so the pip cache stays empty,
* creates `logs/`, `models/`, and `quarantine/`,
* confirms the shipped pretrained model `models/catboost_classifier.cbm`
  is present.

If the pretrained model is missing the gateway still starts but degrades to
static-only verdicts (entropy / extension heuristics only). Run the full
installer + experiment runner to train a replacement - see
`README_STATIC_CLASSIFIER.md`.

### 2b. Full install (gateway + training)

```bash
cd RansomAI-Guard-main
./setup.sh
```

Does everything `setup_gateway.sh` does, plus installs LightGBM, XGBoost,
thrember (with the `signify==0.7.0` + patched `oscrypto` combo it requires),
pyarrow, huggingface_hub, datasets, and git. Required for
`./run_static_experiments.sh`.

## 3. Running the gateway

```bash
./run_gateway.sh
```

`run_gateway.sh` activates `venv/` and execs
`venv/bin/python3 EmailGatewayMain.py`. The Flask Brain spawns in a daemon
thread; the SMTP controller blocks the main thread.

Port 25 is normally privileged on Linux. If you see
`PermissionError: [Errno 13]` at startup, pick **one** of:

```bash
# Option A: run as root
sudo ./run_gateway.sh

# Option B: grant the venv interpreter the bind capability once
sudo setcap CAP_NET_BIND_SERVICE=+eip "$(readlink -f venv/bin/python3)"
./run_gateway.sh

# Option C: lower the privileged-port ceiling (system-wide)
sudo sysctl net.ipv4.ip_unprivileged_port_start=25
./run_gateway.sh
```

(Some distributions - including stock Kali - already allow unprivileged
port 25 binding, in which case `./run_gateway.sh` Just Works as your
regular user.)

You should see:

```
=== RansomGuard Unified Shield Starting ===
Classifier           : CatBoost
Feature format       : EMBER2024 thrember 2568-dim
Block threshold      : 0.9
Quarantine threshold : 0.7
Warn threshold       : 0.5
Brain API starting on 127.0.0.1:5000
SMTP Gateway listening on port 25 | STARTTLS DISABLED (set RG_TLS_CERT / RG_TLS_KEY)
```

## 4. Configuration

All thresholds, paths, and runtime settings live in `config.py` and the
following environment variables (read at import time):

| Variable             | Purpose                                          | Default               |
|----------------------|--------------------------------------------------|-----------------------|
| `RG_TLS_CERT`        | PEM cert chain - enables STARTTLS when set       | unset (plaintext)     |
| `RG_TLS_KEY`         | Private key matching `RG_TLS_CERT`               | unset                 |
| `RG_RELAY_HOST`      | Upstream SMTP host clean mail is forwarded to    | unset (dev: drop)     |
| `RG_RELAY_PORT`      | Upstream SMTP port                               | `25`                  |
| `RG_RELAY_STARTTLS`  | `1` to STARTTLS to the upstream                  | `1`                   |
| `RG_RELAY_USER`      | Upstream SMTP AUTH user                          | unset                 |
| `RG_RELAY_PASS`      | Upstream SMTP AUTH password                      | unset                 |
| `SECRET_KEY`         | Flask secret                                     | dev fallback          |

Risk thresholds and the suspicious-extension list are defined directly in
`config.py`:

```python
BLOCK_THRESHOLD      = 0.9
QUARANTINE_THRESHOLD = 0.7
WARN_THRESHOLD       = 0.5
MAX_FILE_SIZE        = 50 * 1024 * 1024   # 50 MB
```

## 5. Testing the gateway

### Quick scan via the Flask Brain

```bash
curl -F "file=@test_files/encrypted_data.bin" http://127.0.0.1:5000/api/direct-scan | jq
```

Actual response - the high-entropy critical indicator forces a `BLOCK`
even though the weighted score itself is only 0.15:

```json
{
  "verdict": "BLOCK",
  "confidence": 0.0,
  "label": "Unknown",
  "malware_probability": 0.0,
  "reason": "Critical threat detected: Extremely high entropy (likely encrypted)"
}
```

`confidence` and `malware_probability` are `0.0` here because
`encrypted_data.bin` is not a PE file, so no EMBER vector is extracted and the
CatBoost stage never runs - the verdict comes purely from static heuristics.
For a PE input the fields are populated, and note that **`confidence` is the
model's confidence in whichever `label` it chose**, not the probability of
malware - read `malware_probability` for that:

```json
{
  "verdict": "ALLOW",
  "confidence": 0.8622707741549165,
  "label": "Benign",
  "malware_probability": 0.13772922584508349,
  "reason": "File appears safe (score: 0.20)"
}
```

### SMTP-level test (port 25)

In a second terminal:

```bash
swaks --to user@example.com \
      --from sender@example.com \
      --server 127.0.0.1:25 \
      --attach test_files/invoice.pdf.exe
```

The gateway will:

* `554` reject if the attachment is classified `BLOCK`,
* `554` reject and copy the bytes into `quarantine/` if `QUARANTINE`,
* `250 OK` accept (and either relay to `RG_RELAY_HOST` or drop in dev mode).

Sample test artefacts ship in `test_files/`. The table below records the
verdict each one **actually** produces against `/api/direct-scan` on the
current code, which in most cases is not the verdict the sample was originally
designed to provoke:

| File                  | Actual verdict | Score | Why                                                     |
|-----------------------|----------------|-------|---------------------------------------------------------|
| `encrypted_data.bin`  | `BLOCK`        | 0.15  | Entropy > 7.8 trips the critical-indicator override       |
| `eicar.com`           | `ALLOW`        | 0.00  | Needs the unimplemented hash lookup; no static signal     |
| `invoice.pdf.exe`     | `ALLOW`        | 0.20  | ML scores it Benign (p_malware=0.14); `.exe` + small size add the rest |
| `script.vbs`          | `ALLOW`        | 0.10  | Suspicious extension alone is 10% - below the 0.5 WARN gate |
| `large_file.bin`      | `ALLOW`        | 0.00  | 5 MB is far below the 50 MB `MAX_FILE_SIZE` limit         |
| `normal_document.txt` | `ALLOW`        | 0.00  | Benign, as intended                                       |

Two caveats worth understanding before reading these as failures:

* **Double-extension detection is dead code.** A `.pdf.exe` / `.doc.exe` check
  exists in `modules/attachment_extractor.py`, and `config.py` lists those
  patterns in `SUSPICIOUS_EXTENSIONS`, but neither is reachable:
  `attachment_extractor.py` is never imported, and the decision engine only
  tests `os.path.splitext()`, which yields `.exe` and never `.pdf.exe`. The
  SMTP handler posts attachments straight to `/api/direct-scan`, so both paths
  give the same answer.
* **The size limit is enforced in the SMTP handler**
  (`EmailGatewayMain.py:351`), not the decision engine, and rejects at 50 MB.
  `large_file.bin` is 5 MB and will never trip it. Posting an oversize file
  directly to `/api/direct-scan` is not size-checked at all.

The default thresholds are deliberately conservative: a single heuristic is
never enough to quarantine on its own, so single-signal samples land in
`ALLOW`. Tune `WARN_THRESHOLD` / `QUARANTINE_THRESHOLD` in `config.py` if you
want a more aggressive posture.

`large_file.bin` is 5 MB of zero bytes and is not tracked in git. Recreate it
before running the size-limit test:

```bash
dd if=/dev/zero of=test_files/large_file.bin bs=1M count=5
```

Note that `eicar.com` contains the standard EICAR antivirus test string. It is
harmless, but on-access scanners may quarantine it after clone.

## 6. Logs

* `logs/ransomguard.log`         - structured runtime log (rotating).
* `logs/ransomguard_decisions.csv` - one row per verdict (opens in
  LibreOffice / Excel).
* `logs/decisions.jsonl`         - full JSON traces for analytics.
* `quarantine/<filename>.quarantine` - quarantined attachment bytes.

## 7. Troubleshooting

| Symptom                                                       | Fix                                                           |
|---------------------------------------------------------------|---------------------------------------------------------------|
| `Permission denied` binding port 25                           | `sudo ./run_gateway.sh`, or `setcap`, or `sysctl` - see section 3 |
| `models/catboost_classifier.cbm not found`                    | Run `./setup.sh` then `./run_static_experiments.sh train --model catboost --ember-dir <path>` |
| `No space left on device` during install                      | Use `./setup_gateway.sh` instead of `./setup.sh` (~800 MB vs ~3-4 GB) |
| `thrember import still failing` warning during `setup.sh`     | Safe to ignore - the JSONL/Parquet fallback handles vectorisation. Does not apply to `setup_gateway.sh` (thrember is not installed there). |
| Port 5000 already in use                                      | Set `RG_API_PORT=5057` (or edit `API_PORT` in `EmailGatewayMain.py`) |
| `ModuleNotFoundError` for everything, right after a distro upgrade | The venv is pinned to the Python minor version it was built with (`venv/pyvenv.cfg`). A system upgrade (e.g. 3.13 -> 3.14) repoints `venv/bin/python` at the new interpreter while `site-packages` stays under the old `lib/python3.N/`. Delete `venv/` and re-run the installer. |
| `No module named 'aiosmtpd'`                                  | Install it - it is required to import `EmailGatewayMain.py`. The `setup*.sh` scripts include it; a bare `pip install -r requirements.txt` on an older checkout did not. |
| `oscrypto` / `libcrypto` error at runtime                     | Re-run `./setup.sh` - it re-patches `oscrypto` last           |
| Need to test without sending real mail                        | Use the `/api/direct-scan` curl command above                 |

## 8. Project layout (gateway-only view)

```
EmailGatewayMain.py            # SMTP listener + Flask Brain (single process)
config.py                      # thresholds, paths, env-driven settings
excel_logger.py                # CSV + JSONL audit log
requirements.txt               # pip deps (see note below)

modules/static_analyzer.py     # entropy/PE/strings + 2568-dim EMBER extractor
modules/ml_classifier.py       # CatBoost / LightGBM / RandomForest wrappers
modules/decision_engine.py     # weighted risk score + verdict logic
modules/live_feed.py           # in-memory pub/sub behind /events and /api/feed
modules/attachment_extractor.py # UNUSED - never imported (see note below)
modules/email_connector.py      # UNUSED - never imported (see note below)

templates/live.html            # the dashboard served at /
models/catboost_classifier.cbm # pretrained classifier (shipped, 6.4 MB)
models/*_meta.json             # training metrics for the shipped models
test_files/                    # sample attachments for manual testing
logs/                          # runtime + audit logs (git-ignored)
quarantine/                    # bytes for QUARANTINE verdicts (git-ignored)

setup_gateway.sh               # lightweight installer (gateway only, ~800 MB venv)
setup.sh                       # full installer (gateway + training, ~3-4 GB venv)
run_gateway.sh                 # launches the gateway with venv activated
run_static_experiments.sh      # drives the training/comparison experiments
export_ember_to_csv.py         # EMBER2024 -> CSV helper for training

docs/                          # architecture notes and deep dives
Static Model Training/         # per-model training scripts
Static Testing Results/        # metrics, comparison CSV, graphs, methodology
```

**Orphaned assets.** Several files are not wired into the running system:

* `templates/dashboard.html`, `static/css/dashboard.css`, and
  `static/js/dashboard.js` are left over from an earlier UI. Nothing renders
  them - `/` serves the self-contained `templates/live.html`, which references
  no files under `static/`.
* `modules/attachment_extractor.py` and `modules/email_connector.py` define
  `AttachmentExtractor` and `EmailConnector` but are imported by nothing.
  `EmailGatewayMain.py` walks MIME parts itself and has no IMAP-polling mode.

They are kept for reference; deleting them would not change behaviour.

**Dependencies.** `requirements.txt` covers the gateway and the training
scripts. Note that `aiosmtpd` is a hard runtime requirement: without it
`EmailGatewayMain.py` cannot import. The two `setup*.sh` installers pin their
own package lists and do not read `requirements.txt`.

For the experiments behind the model in `models/`, see
**`README_STATIC_CLASSIFIER.md`**.

---

## License

Copyright (c) 2026, The University of North Carolina Wilmington.
All rights reserved.

Distributed under the 3-clause BSD License - see [`LICENSE`](LICENSE) for the
full text.
