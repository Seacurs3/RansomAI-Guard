"""
RansomGuard Email Shield - Configuration
"""

import os

class Config:
    """Application configuration"""

    # Application settings
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'dev-secret-key-change-in-production'
    DEBUG = True

    # Directories
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    QUARANTINE_DIR = os.path.join(BASE_DIR, 'quarantine')
    LOGS_DIR = os.path.join(BASE_DIR, 'logs')
    MODELS_DIR = os.path.join(BASE_DIR, 'models')

    # Email settings
    DEFAULT_IMAP_SERVER = 'imap.gmail.com'
    DEFAULT_IMAP_PORT = 993

    # Inbound SMTP listener — STARTTLS support
    # If both cert and key are provided, the gateway advertises STARTTLS
    # (required by Microsoft 365 inbound connectors). Cert must be a public
    # CA-issued chain matching the connector hostname.
    TLS_CERT_PATH = os.environ.get('RG_TLS_CERT')   # e.g. /etc/letsencrypt/live/mx.example.com/fullchain.pem
    TLS_KEY_PATH  = os.environ.get('RG_TLS_KEY')    # e.g. /etc/letsencrypt/live/mx.example.com/privkey.pem

    # Upstream relay — where clean mail is forwarded after scanning.
    # Leave RELAY_HOST unset to disable relay (dev mode: accept + drop).
    RELAY_HOST          = os.environ.get('RG_RELAY_HOST')
    RELAY_PORT          = int(os.environ.get('RG_RELAY_PORT', '25'))
    RELAY_USE_STARTTLS  = os.environ.get('RG_RELAY_STARTTLS', '1') == '1'
    RELAY_USERNAME      = os.environ.get('RG_RELAY_USER')
    RELAY_PASSWORD      = os.environ.get('RG_RELAY_PASS')

    # Detection thresholds
    BLOCK_THRESHOLD = 0.9       # Risk score >= 0.9 = BLOCK
    QUARANTINE_THRESHOLD = 0.7  # Risk score >= 0.7 = QUARANTINE
    WARN_THRESHOLD = 0.5        # Risk score >= 0.5 = WARN

    # File analysis settings
    MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MB
    HIGH_ENTROPY_THRESHOLD = 7.0
    SUSPICIOUS_EXTENSIONS = [
        '.exe', '.scr', '.bat', '.cmd', '.com', '.pif',
        '.vbs', '.js', '.jar', '.zip', '.rar', '.7z',
        '.docm', '.xlsm', '.pptm',
        '.pdf.exe', '.doc.exe'
    ]

    # Machine Learning
    ML_MODEL_PATH = os.path.join(MODELS_DIR, 'ransomware_classifier.pkl')
    ML_SCALER_PATH = os.path.join(MODELS_DIR, 'feature_scaler.pkl')

    # LightGBM model (best performer per Static Testing Results/model_comparison.csv:
    # 98.95% accuracy, 99.95% AUC-ROC, ~244k samples/sec, 13.5 MB).
    # Train with: python "Static Model Training/train_lightgbm.py" --ember-dir <path>
    LIGHTGBM_MODEL_PATH = os.path.join(MODELS_DIR, 'lightgbm_classifier.txt')

    # CatBoost model (fastest, smallest — runner-up in accuracy:
    # 98.03% accuracy, ~304k samples/sec, 2.1 MB).
    # Pre-trained model shipped at models/catboost_classifier.cbm.
    CATBOOST_MODEL_PATH = os.path.join(MODELS_DIR, 'catboost_classifier.cbm')

    # Logging
    LOG_FILE = os.path.join(LOGS_DIR, 'ransomguard.log')
    DECISION_LOG = os.path.join(LOGS_DIR, 'decisions.jsonl')

    @staticmethod
    def init_app():
        """Initialize application directories"""
        for directory in [Config.QUARANTINE_DIR, Config.LOGS_DIR, Config.MODELS_DIR]:
            os.makedirs(directory, exist_ok=True)
