"""
RansomGuard Email Shield - Unified Application
===============================================
Phase 1 — SMTP Gateway  (port 25):    intercepts email attachments
Phase 2 — Flask Brain   (port 5000):  analyses each attachment

Analysis pipeline per file:
  1. Static analysis  → produces EMBER2024 2568-dim feature vector + metadata
  2. Hash lookup      → MalwareBazaar (known bad) + CIRCL (known clean)
     • Known bad  → BLOCK immediately (confidence 1.0, no ML needed)
     • Known clean → ALLOW immediately (confidence 1.0, no ML needed)
  3. ML classifier    → CatBoost on 2568-dim EMBER2024 thrember vector
                         (in-use stand-in until the LightGBM weights are
                         retrained; benchmark: 98.03% acc, ~304k samples/sec)
  4. Decision engine  → final BLOCK / QUARANTINE / WARN / ALLOW + reason
  5. Excel logger     → audit trail

All thresholds, paths, and settings are defined in config.py only.
"""

import asyncio
import threading
import requests
import os
import ssl
import smtplib
import tempfile
import logging
import json
import queue
from email import message_from_bytes
from flask import Flask, request, jsonify, render_template, Response
from aiosmtpd.controller import Controller

from config import Config
from modules.static_analyzer import StaticAnalyzer
from modules.ml_classifier import (
    CatBoostMalwareClassifier,
    LABEL_NAMES,
    LABEL_BENIGN,
    LABEL_MALWARE,
)
from modules.decision_engine import DecisionEngine
from modules.live_feed import feed
from excel_logger import log_decision

# Initialise app directories (quarantine, logs, models)
Config.init_app()

# ══════════════════════════════════════════════════════════════════════════════
# LOGGING
# ══════════════════════════════════════════════════════════════════════════════
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.FileHandler(Config.LOG_FILE),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("RansomGuard")

GATEWAY_PORT         = int(os.environ.get("RG_SMTP_PORT", "25"))
API_PORT             = int(os.environ.get("RG_API_PORT", "5000"))
THREAT_INTEL_TIMEOUT = 8
MAX_ATTACHMENT_SIZE  = Config.MAX_FILE_SIZE


# ══════════════════════════════════════════════════════════════════════════════
# MODULE INITIALISATION
# ══════════════════════════════════════════════════════════════════════════════
static_analyzer = StaticAnalyzer()

ml_classifier = CatBoostMalwareClassifier(
    model_path=Config.CATBOOST_MODEL_PATH,
)

# DecisionEngine reads thresholds from Config directly (via config.py import)
decision_engine = DecisionEngine()

# Load pre-trained CatBoost model
try:
    if ml_classifier.load_model():
        logger.info("✓ CatBoost model loaded (EMBER2024 thrember 2568-dim)")
    else:
        logger.warning(
            "CatBoost model not found at %s — static analysis only until trained. "
            "Train via: python \"Static Model Training/train_catboost.py\" --ember-dir <path>",
            Config.CATBOOST_MODEL_PATH,
        )
except Exception as exc:
    logger.warning(f"CatBoost model load failed: {exc}")


# ══════════════════════════════════════════════════════════════════════════════
# FLASK BRAIN
# ══════════════════════════════════════════════════════════════════════════════
app = Flask(__name__)


# ── Live UI ───────────────────────────────────────────────────────────────────
@app.route("/")
def live_ui():
    """Live dashboard showing every email/attachment passing through the gateway."""
    return render_template("live.html")


@app.route("/api/feed")
def api_feed():
    """Snapshot of recent gateway events (JSON)."""
    return jsonify(feed.history())


@app.route("/events")
def events():
    """Server-Sent Events stream of gateway activity for the live UI."""
    def stream():
        q = feed.subscribe()
        try:
            # Replay recent history so a newly-opened tab isn't blank.
            for evt in feed.history():
                yield f"data: {json.dumps(evt)}\n\n"
            while True:
                try:
                    evt = q.get(timeout=15)
                    yield f"data: {json.dumps(evt)}\n\n"
                except queue.Empty:
                    yield ": keepalive\n\n"   # comment line keeps the connection open
        finally:
            feed.unsubscribe(q)

    return Response(
        stream(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/api/direct-scan", methods=["POST"])
def direct_scan():
    uploaded = request.files.get("file")
    if not uploaded:
        logger.warning("Scan requested with no file")
        return jsonify({"verdict": "ERROR", "reason": "No file uploaded"}), 400

    with tempfile.NamedTemporaryFile(delete=False, suffix=uploaded.filename) as tmp:
        uploaded.save(tmp.name)
        file_path = tmp.name

    logger.info(f"Scanning: {uploaded.filename}")

    try:
        # ── Step 1: Static analysis (produces EMBER2024 vector + metadata) ───
        analysis = static_analyzer.analyze_file(file_path)

        # ── Step 2: Hash lookup — definitive fast-path decisions ──────────────
        if analysis.get("ti_known_malware"):
            family = analysis.get("ti_malware_family", "Unknown")
            logger.warning(
                f"BLOCK (known malware) | file={uploaded.filename} | "
                f"family={family} | sha256={analysis.get('sha256','')[:16]}…"
            )
            _log(uploaded.filename, "BLOCK", 1.0,
                 analysis, f"Known malware — {family}")
            return jsonify({
                "verdict":    "BLOCK",
                "confidence": 1.0,
                "reason":     f"Known malware hash match — family: {family}",
                "source":     "MalwareBazaar",
            })

        if analysis.get("ti_known_clean"):
            logger.info(
                f"ALLOW (known clean) | file={uploaded.filename} | "
                f"source={analysis.get('ti_source','CIRCL')}"
            )
            _log(uploaded.filename, "ALLOW", 1.0,
                 analysis, "Known clean file — CIRCL confirmed")
            return jsonify({
                "verdict":    "ALLOW",
                "confidence": 1.0,
                "reason":     "Known clean file confirmed by CIRCL HASHLOOKUP",
                "source":     "CIRCL",
            })

        # ── Step 3: ML classification on EMBER2024 vector ────────────────────
        if ml_classifier.is_trained:
            prediction = ml_classifier.predict_from_analysis(analysis)
        else:
            logger.warning("ML model not loaded — defaulting to static-only verdict")
            prediction = {
                "label":               LABEL_BENIGN,
                "label_name":          "Unknown",
                "is_malware":          False,
                "confidence":          0.0,
                "malware_probability": 0.0,
                "benign_probability":  1.0,
            }

        # ── Step 4: Decision engine ───────────────────────────────────────────
        decision = decision_engine.evaluate(
            analysis,
            prediction,
            {
                "filename":        uploaded.filename,
                "block_threshold": Config.BLOCK_THRESHOLD,
            },
        )

        action     = decision["action"]
        confidence = prediction.get("confidence", 0.0)
        reason     = decision.get("reason", "Analysis completed")

        logger.info(
            f"{action} | file={uploaded.filename} | "
            f"label={prediction.get('label_name','?')} | "
            f"confidence={confidence:.3f} | "
            f"malware_prob={prediction.get('malware_probability',0):.3f}"
        )

        _log(uploaded.filename, action, confidence, analysis, reason)

        return jsonify({
            "verdict":             action,
            "confidence":          confidence,
            "label":               prediction.get("label_name", "Unknown"),
            "malware_probability": prediction.get("malware_probability", 0.0),
            "reason":              reason,
        })

    except Exception as exc:
        logger.error(f"Scan error for {uploaded.filename}: {exc}", exc_info=True)
        return jsonify({"verdict": "BLOCK", "reason": "Internal analysis error"}), 500

    finally:
        try:
            os.unlink(file_path)
        except Exception:
            pass


def _log(filename: str, verdict: str, confidence: float,
         analysis: dict, reason: str):
    """Write a decision record to the Excel audit log."""
    try:
        log_decision({
            "filename":        filename,
            "verdict":         verdict,
            "risk_score":      analysis.get("risk_score", 0),
            "confidence":      confidence,
            "entropy":         analysis.get("entropy", 0),
            "suspicious_apis": len(analysis.get("suspicious_apis", [])),
            "is_packed":       analysis.get("is_packed", False),
            "sha256":          analysis.get("sha256", ""),
            "ti_source":       analysis.get("ti_source", ""),
            "ti_family":       analysis.get("ti_malware_family", ""),
            "reason":          reason,
        })
    except Exception as exc:
        logger.warning(f"Excel log error: {exc}")


def run_flask():
    logger.info(f"Brain API starting on 127.0.0.1:{API_PORT}")
    logger.info(f"Live UI available at  http://127.0.0.1:{API_PORT}/")
    app.run(
        host="127.0.0.1",
        port=API_PORT,
        debug=False,
        use_reloader=False,
        threaded=True,        # SSE clients hold a connection open
    )


# ══════════════════════════════════════════════════════════════════════════════
# UPSTREAM RELAY
# ══════════════════════════════════════════════════════════════════════════════
def relay_message(envelope) -> tuple[bool, str]:
    """Forward a clean envelope to the configured upstream mailserver.

    Returns (ok, smtp_response). If no relay host is configured the message
    is accepted and dropped (dev mode) — ok=True with a synthetic response.
    """
    if not Config.RELAY_HOST:
        logger.warning("No RG_RELAY_HOST configured — accepting and dropping message (dev mode)")
        return True, "250 OK (no relay configured)"

    mail_from = envelope.mail_from
    rcpt_tos  = envelope.rcpt_tos
    content   = envelope.content  # bytes

    try:
        with smtplib.SMTP(Config.RELAY_HOST, Config.RELAY_PORT, timeout=30) as smtp:
            smtp.ehlo()
            if Config.RELAY_USE_STARTTLS and smtp.has_extn("starttls"):
                smtp.starttls(context=ssl.create_default_context())
                smtp.ehlo()
            if Config.RELAY_USERNAME and Config.RELAY_PASSWORD:
                smtp.login(Config.RELAY_USERNAME, Config.RELAY_PASSWORD)
            smtp.sendmail(mail_from, rcpt_tos, content)
        logger.info(f"Relayed to {Config.RELAY_HOST}:{Config.RELAY_PORT} | from={mail_from} | to={rcpt_tos}")
        return True, "250 OK"
    except Exception as exc:
        logger.error(f"Relay to {Config.RELAY_HOST}:{Config.RELAY_PORT} failed: {exc}", exc_info=True)
        return False, "451 Upstream relay failure"


# ══════════════════════════════════════════════════════════════════════════════
# SMTP GATEWAY
# ══════════════════════════════════════════════════════════════════════════════
class RansomwareGateway:

    async def handle_DATA(self, server, session, envelope):
        msg = message_from_bytes(envelope.content)

        # Collect attachment parts up front so the live feed can report the count.
        attachments = []
        for part in msg.walk():
            if part.get_content_maintype() == "multipart":
                continue
            if part.get("Content-Disposition") is None:
                continue
            filename = part.get_filename()
            if not filename:
                continue
            payload = part.get_payload(decode=True)
            if payload is None:
                continue
            attachments.append((filename, payload))

        mail_from = envelope.mail_from or "?"
        rcpt_tos  = ", ".join(envelope.rcpt_tos or []) or "?"
        subject   = msg.get("Subject", "(no subject)")

        logger.info(
            f"SMTP DATA received — from={mail_from} to={rcpt_tos} "
            f"subject={subject!r} attachments={len(attachments)}"
        )
        feed.publish(
            "email_received",
            mail_from=mail_from,
            rcpt_tos=rcpt_tos,
            subject=subject,
            attachments=len(attachments),
        )

        for filename, payload in attachments:
            size = len(payload)
            logger.info(f"Attachment intercepted: {filename} ({size:,} bytes)")

            if size > MAX_ATTACHMENT_SIZE:
                logger.warning(f"Attachment too large — blocked: {filename}")
                feed.publish("attachment_scanned", filename=filename, size=size,
                             verdict="BLOCK", confidence=1.0, label="",
                             reason="Attachment exceeds size limit")
                feed.publish("email_done", outcome="REJECTED",
                             summary=f"Rejected — {filename} too large",
                             detail="554 Attachment exceeds size limit")
                return "554 Attachment exceeds size limit"

            try:
                response = requests.post(
                    f"http://127.0.0.1:{API_PORT}/api/direct-scan",
                    files={"file": (filename, payload)},
                    timeout=90,
                )

                if response.status_code != 200:
                    logger.error(f"Brain returned HTTP {response.status_code}")
                    feed.publish("email_done", outcome="ERROR",
                                 summary=f"Scan failure for {filename}",
                                 detail=f"Brain returned HTTP {response.status_code}")
                    return "451 Temporary scanning failure"

                result  = response.json()
                verdict = result.get("verdict", "ALLOW")

                feed.publish(
                    "attachment_scanned",
                    filename=filename,
                    size=size,
                    verdict=verdict,
                    confidence=result.get("confidence", 0.0),
                    label=result.get("label", ""),
                    reason=result.get("reason", ""),
                )

                if verdict == "BLOCK":
                    logger.warning(
                        f"BLOCKED | file={filename} | "
                        f"label={result.get('label','?')} | "
                        f"confidence={result.get('confidence',0):.3f} | "
                        f"reason={result.get('reason','')}"
                    )
                    feed.publish("email_done", outcome="BLOCKED",
                                 summary=f"Blocked — {filename}",
                                 detail=result.get("reason", ""))
                    return "554 Malicious attachment detected and blocked"

                elif verdict == "QUARANTINE":
                    q_path = os.path.join(
                        Config.QUARANTINE_DIR,
                        f"{filename}.quarantine"
                    )
                    try:
                        with open(q_path, "wb") as fh:
                            fh.write(payload)
                        logger.warning(
                            f"QUARANTINED | file={filename} | "
                            f"saved to {q_path} | reason={result.get('reason','')}"
                        )
                    except Exception as qe:
                        logger.error(f"Quarantine save failed: {qe}")
                    feed.publish("email_done", outcome="QUARANTINED",
                                 summary=f"Quarantined — {filename}",
                                 detail=result.get("reason", ""))
                    return "554 Suspicious attachment quarantined for review"

                elif verdict == "WARN":
                    logger.warning(
                        f"WARN (delivered) | file={filename} | "
                        f"reason={result.get('reason','')}"
                    )
                    # Continue to next attachment before delivering

            except Exception as exc:
                logger.error(
                    f"Gateway error scanning {filename}: {exc}",
                    exc_info=True,
                )
                feed.publish("email_done", outcome="ERROR",
                             summary=f"Error scanning {filename}",
                             detail=str(exc))
                return "451 Security service unavailable"

        logger.info("Email passed inspection — relaying upstream")
        ok, response = relay_message(envelope)
        feed.publish(
            "email_done",
            outcome="DELIVERED" if ok else "RELAY-FAIL",
            summary="Email passed inspection" if ok else "Upstream relay failed",
            detail=response,
        )
        return response


def _build_tls_context():
    """Load server-side TLS cert/key for STARTTLS, if configured."""
    if not (Config.TLS_CERT_PATH and Config.TLS_KEY_PATH):
        return None
    ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    ctx.load_cert_chain(certfile=Config.TLS_CERT_PATH, keyfile=Config.TLS_KEY_PATH)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    return ctx


def start_smtp():
    """Start the SMTP gateway in the background (non-blocking).

    aiosmtpd's Controller runs its own event loop in a dedicated thread, so
    this returns immediately. Returns the controller (or None on failure) —
    a bind failure here must NOT take down the Flask UI, so callers handle it.
    """
    tls_ctx = _build_tls_context()
    controller = Controller(
        RansomwareGateway(),
        hostname="0.0.0.0",
        port=GATEWAY_PORT,
        tls_context=tls_ctx,            # advertises STARTTLS when set
        require_starttls=False,         # M365 will use it; dev/plaintext still works
    )
    controller.start()                  # binds the port in its own loop thread
    starttls_state = "enabled" if tls_ctx else "DISABLED (set RG_TLS_CERT / RG_TLS_KEY)"
    logger.info(f"SMTP Gateway listening on port {GATEWAY_PORT} | STARTTLS {starttls_state}")
    return controller


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    logger.info("=== RansomGuard Unified Shield Starting ===")
    logger.info(f"Classifier           : CatBoost")
    logger.info(f"Feature format       : EMBER2024 thrember 2568-dim")
    logger.info(f"Block threshold      : {Config.BLOCK_THRESHOLD}")
    logger.info(f"Quarantine threshold : {Config.QUARANTINE_THRESHOLD}")
    logger.info(f"Warn threshold       : {Config.WARN_THRESHOLD}")

    # Start the SMTP gateway in the background. A bind failure (e.g. port 25
    # without root) must not stop the Flask UI from coming up, so it's caught.
    try:
        start_smtp()
    except PermissionError:
        logger.error(
            f"Permission denied binding SMTP port {GATEWAY_PORT}. "
            f"Re-run with a high port (RG_SMTP_PORT=2525) or with sudo. "
            f"The Live UI is still starting."
        )
    except Exception as exc:
        logger.error(
            f"SMTP gateway failed to start on port {GATEWAY_PORT}: {exc}. "
            f"The Live UI is still starting.",
            exc_info=True,
        )

    # Flask Brain + Live UI runs in the MAIN thread (blocks here, serving the
    # dashboard at http://127.0.0.1:{API_PORT}/ ). Keeping it on the main thread
    # makes the UI resilient to SMTP startup problems.
    run_flask()
