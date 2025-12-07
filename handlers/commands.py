import logging
from pyrogram import Client, filters
from pyrogram.types import Message, InlineKeyboardMarkup, InlineKeyboardButton
from pyrogram.enums import ParseMode
from bot import app, user_data
from utils.tts import get_voice_emoji, get_voice_name
logger = logging.getLogger(__name__)

@app.on_message(filters.command("start"))
async def start_command(client: Client, message: Message):
    user_id = message.from_user.id
    user_name = message.from_user.first_name
    
    logger.info(f"📨 /start dari user {user_id}: {user_name}")
    
    # Initialize user dengan mode default
    if user_id not in user_data:
        user_data[user_id] = {
            'mode': 'text_to_speech', 
            'auto_mode': True,
            'language_tone': 'halus',
            'voice_type': 'neneng'  # Default ke suara perempuan
        }
    
    welcome_text = f""" ~|~ BahSunBot ~|~

Wilujeng Sumping {user_name}! 👋

~*🤖 Mode Otomatis Aktif*~
Bot bakal otomatis milih mode anu cocog:

📝 *Text-to-Speech Mode:* Ketik teks Indonesia/Sunda → suara Sunda
🎤 *Voice-to-Voice Mode:* Kirim suara Indonesia/Sunda → suara Sunda

~*Cara Pake:*~
• Ketik naon wae make bahasa Indonesia/Sunda atawa kirim pesan suara, bot bakal ngabales otomatis sesuai input anjeun

~*🗣️ Pilihan Suara & Bahasa*~
*) Pilih bahasa halus/kasar
• Ketik "ganti ke halus" pikeun bahasa sopan
• Ketik "ganti ke kasar" pikeun bahasa gaul
*) Pilih suara nanang/neneng
• Ketik "ganti suara nanang" pikeun suara pameget
• Ketik "ganti suara neneng" pikeun suara istri

Bot siap dipaké! 🚀
"""
    await message.reply_text(welcome_text, parse_mode=ParseMode.MARKDOWN)

@app.on_message(filters.command("suara"))
async def select_voice_command(client: Client, message: Message):
    user_id = message.from_user.id
    logger.info(f"📨 /suara dari user {user_id}")
    
    if user_id not in user_data:
        user_data[user_id] = {
            'mode': 'text_to_speech', 
            'auto_mode': True,
            'language_tone': 'halus',
            'voice_type': 'neneng'
        }
    
    current_voice = user_data[user_id].get('voice_type', 'neneng')
    voice_emoji = get_voice_emoji(current_voice)
    voice_name = get_voice_name(current_voice)
    
    voice_status = f"*Suara ayeuna:* {voice_emoji} {voice_name}\n\n"
    
    keyboard = InlineKeyboardMarkup([
        [
            InlineKeyboardButton("👩 Neneng (Istri)", callback_data="voice_neneng"),
            InlineKeyboardButton("👨 Nanang (Pameget)", callback_data="voice_nanang")
        ]
    ])
    
    await message.reply_text(
        f"{voice_status}*Pilih Suara:*\n\n"
        "👩 *Neneng:* Suara istri Sunda\n"
        "👨 *Nanang:* Suara pameget Sunda\n\n"
        "_Suara bakal otomatis disesuaikan sama AI supaya lebih natural!_",
        reply_markup=keyboard,
        parse_mode=ParseMode.MARKDOWN
    )

@app.on_message(filters.command("bahasa"))
async def select_language_command(client: Client, message: Message):
    user_id = message.from_user.id
    logger.info(f"📨 /bahasa dari user {user_id}")
    
    if user_id not in user_data:
        user_data[user_id] = {
            'mode': 'text_to_speech', 
            'auto_mode': True,
            'language_tone': 'halus',
            'voice_type': 'neneng'
        }
    
    current_tone = user_data[user_id]['language_tone']
    current_voice = user_data[user_id].get('voice_type', 'neneng')
    
    if current_tone == 'auto':
        tone_status = "🤖 Otomatis (Bot pilih sendiri)"
    elif current_tone == 'halus':
        tone_status = "🎩 Halus (Sopan/Formal)"
    else:
        tone_status = "😎 Kasar (Gaul/Santai)"
    
    voice_emoji = get_voice_emoji(current_voice)
    voice_name = get_voice_name(current_voice)
    
    status_text = f"*Bahasa Sunda ayeuna:* {tone_status}\n"
    status_text += f"*Suara ayeuna:* {voice_emoji} {voice_name}\n\n"
    
    keyboard = InlineKeyboardMarkup([
        [
            InlineKeyboardButton("🎩 Halus (Sopan)", callback_data="lang_halus"),
            InlineKeyboardButton("😎 Kasar (Gaul)", callback_data="lang_kasar")
        ],
        [
            InlineKeyboardButton("🤖 Otomatis", callback_data="lang_auto")
        ]
    ])
    
    await message.reply_text(
        f"{status_text}*Pilih Bahasa Sunda:*\n\n"
        "🎩 *Halus:* Bahasa sopan, formal (hatur nuhun, hapunten)\n"
        "😎 *Kasar:* Bahasa gaul, santai (nuhun, punten)\n"
        "🤖 *Otomatis:* Bot deteksi otomatis dari konteks",
        reply_markup=keyboard,
        parse_mode=ParseMode.MARKDOWN
    )

@app.on_message(filters.command("pengaturan"))
async def settings_command(client: Client, message: Message):
    user_id = message.from_user.id
    logger.info(f"📨 /pengaturan dari user {user_id}")
    
    if user_id not in user_data:
        user_data[user_id] = {
            'mode': 'text_to_speech', 
            'auto_mode': True,
            'language_tone': 'halus',
            'voice_type': 'neneng'
        }
    
    user_settings = user_data[user_id]
    
    # Status current settings
    current_voice = user_settings.get('voice_type', 'neneng')
    voice_emoji = get_voice_emoji(current_voice)
    voice_name = get_voice_name(current_voice)
    
    current_tone = user_settings.get('language_tone', 'halus')
    if current_tone == 'auto':
        tone_status = "🤖 Otomatis"
    elif current_tone == 'halus':
        tone_status = "🎩 Halus (Sopan)"
    else:
        tone_status = "😎 Kasar (Gaul)"
    
    auto_mode = user_settings.get('auto_mode', True)
    auto_status = "✅ Aktif" if auto_mode else "❌ Nonaktif"
    
    settings_text = f"""⚙️ *Pengaturan Bot*

🗣️ *Suara:* {voice_emoji} {voice_name}
🗨️ *Bahasa:* {tone_status}  
🤖 *Auto Mode:* {auto_status}

*Perintah Pengaturan:*
/suara - Ganti suara Neneng/Nanang
/bahasa - Atur bahasa halus/kasar

*Perintah Cepat:*
• "ganti suara neneng" - Suara perempuan
• "ganti suara nanang" - Suara pria
• "ganti ke halus" - Bahasa sopan
• "ganti ke kasar" - Bahasa gaul"""
    
    await message.reply_text(settings_text, parse_mode=ParseMode.MARKDOWN)