import logging
from pyrogram import Client
from pyrogram.types import CallbackQuery, InlineKeyboardMarkup, InlineKeyboardButton
from pyrogram.enums import ParseMode
from bot import app, user_data
logger = logging.getLogger(__name__)

@app.on_callback_query()
async def handle_callback_query(client: Client, callback_query: CallbackQuery):
    user_id = callback_query.from_user.id
    data = callback_query.data
    
    logger.info(f"📨 Callback dari user {user_id}: {data}")
    await callback_query.answer()
    
    if user_id not in user_data:
        user_data[user_id] = {
            'mode': 'text_to_speech', 
            'auto_mode': True,
            'language_tone': 'halus'
        }
    
    if data.startswith('mode_'):
        selected_mode = data.split('_', 1)[1]
        user_data[user_id]['mode'] = selected_mode
        user_data[user_id]['auto_mode'] = False  # Manual override
        
        mode_emoji = "📝" if selected_mode == "text_to_speech" else "🎤"
        mode_name = "Text-to-Speech" if selected_mode == "text_to_speech" else "Voice-to-Voice"
        
        if selected_mode == "text_to_speech":
            instructions = "\n\n📝 *Cara pakai:*\nKetik kalimat Indonesia → dapet suara Sunda!"
        else:
            instructions = "\n\n🎤 *Cara pakai:*\nKirim suara Indonesia → langsung dapet suara Sunda!"
        
        await callback_query.edit_message_text(
            f"{mode_emoji} *Mode manual diatur:* {mode_name}\n🔧 *Auto Mode:* Nonaktif{instructions}",
            parse_mode=ParseMode.MARKDOWN
        )
        
    elif data.startswith('auto_mode_'):
        auto_setting = data.split('_')[2] == 'on'
        user_data[user_id]['auto_mode'] = auto_setting
        
        status_text = "✅ Aktif - Bot bakal otomatis milih mode nu cocog!" if auto_setting else "❌ Nonaktif - Mode manual aktif"
        
        await callback_query.edit_message_text(
            f"🤖 *Auto Mode:* {status_text}\n\n"
            f"*Mode ayeuna:* {'📝 Text-to-Speech' if user_data[user_id]['mode'] == 'text_to_speech' else '🎤 Voice-to-Voice'}",
            parse_mode=ParseMode.MARKDOWN
        )
    
    elif data.startswith('lang_'):
        selected_tone = data.split('_', 1)[1]
        user_data[user_id]['language_tone'] = selected_tone
        
        if selected_tone == 'auto':
            tone_emoji = "🤖"
            tone_name = "Otomatis"
            instructions = "\n\n🤖 *Cara kerja:*\nBot bakal otomatis milih bahasa halus/kasar berdasarkan konteks kalimat anjeun!"
        elif selected_tone == 'halus':
            tone_emoji = "🎩"
            tone_name = "Halus (Sopan)"
            instructions = "\n\n🎩 *Bahasa Sunda Halus:*\nSemua terjemahan bakal make bahasa sopan jeung formal!"
        else:  # kasar
            tone_emoji = "😎"
            tone_name = "Kasar (Gaul)"
            instructions = "\n\n😎 *Bahasa Sunda Kasar:*\nSemua terjemahan bakal make bahasa gaul jeung santai!"
        
        await callback_query.edit_message_text(
            f"{tone_emoji} *Bahasa Sunda diatur:* {tone_name}{instructions}",
            parse_mode=ParseMode.MARKDOWN
        )