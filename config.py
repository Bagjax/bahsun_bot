import os
import logging
from dotenv import load_dotenv

try:
    from pydub import AudioSegment
    from pydub.utils import which
    AudioSegment.converter = which("ffmpeg")
    AudioSegment.ffmpeg = which("ffmpeg")
    AudioSegment.ffprobe = which("ffprobe")
    PYDUB_AVAILABLE = True
except ImportError:
    PYDUB_AVAILABLE = False
    print("⚠️ pydub tidak tersedia - fitur suara mungkin terbatas")

# ============ Configuration ============
load_dotenv()

# MTProto Configuration
API_ID_KEY = int(os.getenv("API_ID")) if os.getenv("API_ID") else None
API_HASH_KEY = os.getenv("API_HASH")
BOT_PHONE = os.getenv("BOT_PHONE")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Debug environment variables
print(f"🔍 API ID: {'✅ Found' if API_ID_KEY else '❌ Missing'}")
print(f"🔍 API Hash: {'✅ Found' if API_HASH_KEY else '❌ Missing'}")
print(f"🔍 Bot Phone: {'✅ Found' if BOT_PHONE else '❌ Missing'}")
print(f"🔍 Gemini Key: {'✅ Found' if GEMINI_API_KEY else '❌ Missing'}")

# ============ Setup Logging ============
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)