import os
import logging
import google.generativeai as genai
import speech_recognition as sr
from pyrogram import Client
from pyrogram.types import BotCommand, BotCommandScopeDefault
from config import *

# Setup logging
logger = logging.getLogger(__name__)

# ============ Gemini AI Setup ============
model = None
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel("gemini-2.5-flash")
    logger.info("✅ Gemini AI configured successfully")
else:
    logger.error("❌ GEMINI_API_KEY tidak ditemukan!")

# ============ Speech Recognition Setup ============
recognizer = sr.Recognizer()

# ============ User Sessions ============
user_data = {}

# Rate limiting for API calls
last_api_call = {}
API_COOLDOWN = 1

# ============ Initialize MTProto Client ============
if not all([API_ID_KEY, API_HASH_KEY, BOT_PHONE]):
    logger.error("❌ Konfigurasi MTProto tidak lengkap! Periksa file .env")
    exit(1)

session_name = f"bot_{BOT_PHONE.replace('+', '').replace('-', '')}"
app = Client(session_name, api_id=API_ID_KEY, api_hash=API_HASH_KEY, phone_number=BOT_PHONE)

logger.info("✅ Bot initialized successfully")