import logging
import os
from datetime import datetime

# ==============================
# Log Directory
# ==============================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_DIR = os.path.join(BASE_DIR, "logs")

os.makedirs(LOG_DIR, exist_ok=True)

# ==============================
# Log File
# ==============================

LOG_FILE = datetime.now().strftime("%Y-%m-%d_%H-%M-%S.log")
LOG_PATH = os.path.join(LOG_DIR, LOG_FILE)

# ==============================
# Logger Configuration
# ==============================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(filename)s | %(funcName)s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)