import os
import tempfile
import logging
from pyrogram import Client, filters
from pyrogram.types import Message, InlineKeyboardMarkup, InlineKeyboardButton
from pyrogram.enums import ParseMode, ChatAction
from bot import app, user_data
from utils.nlp import detect_intent_and_mode
from utils.conversation import chat_in_sundanese
from utils.tts import generate_sundanese_tts, get_voice_emoji, get_voice_name
from utils.stt import speech_to_text_indonesian

logger = logging.getLogger(__name__)

def init_user_data(user_id):
    """Initialize user data with defaults"""
    if user_id not in user_data:
        user_data[user_id] = {
            'mode': 'text_to_speech', 
            'auto_mode': True,
            'language_tone': 'halus',
            'voice_type': 'neneng',
            'conversation_history': []
        }

def create_mode_selection_keyboard():
    """Create keyboard for mode selection"""
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("✅ Auto ke Text Mode", callback_data="mode_text_to_speech")],
        [InlineKeyboardButton("🎤 Tetap Voice Mode", callback_data="continue_voice")]
    ])

def create_voice_mode_keyboard():
    """Create keyboard for voice mode selection"""  
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("✅ Auto ke Voice Mode", callback_data="mode_voice_to_voice")],
        [InlineKeyboardButton("📝 Tetap Text Mode", callback_data="continue_text_from_voice")]
    ])

async def send_voice_response(client, message, sundanese_response, voice_type):
    """Handle voice response generation and sending"""
    try:
        await client.send_chat_action(message.chat.id, ChatAction.UPLOAD_AUDIO)
        voice_path = generate_sundanese_tts(sundanese_response, voice_type)
        
        if voice_path and os.path.exists(voice_path):
            await message.reply_voice(voice_path)
            os.remove(voice_path)
            return True
        else:
            await message.reply_text(f"🌄 {sundanese_response}")
            return False
    except Exception as e:
        logger.error(f"Error voice: {e}")
        await message.reply_text(f"🌄 {sundanese_response}")
        return False

async def handle_nlp_intent(message, user_id, intent):
    """Handle NLP detected intents"""
    intent_responses = {
        'switch_to_voice': ("🎤 *Geus pindah ka Mode Suara!*\n\nAyeuna kirim pesan suara, abdi bakal ngabales ku suara Sunda!", 'voice_to_voice'),
        'switch_to_text': ("📝 *Geus pindah ka Mode Téks!*\n\nAyeuna ketik naon waé, abdi bakal ngabales ku suara Sunda!", 'text_to_speech'),
        'switch_to_halus': ("🎩 *Geus pindah ka Basa Halus!*\n\nAyeuna sadaya paguneman bakal make basa Sunda sopan!", None),
        'switch_to_kasar': ("😎 *Geus pindah ka Basa Kasar!*\n\nAyeuna sadaya paguneman bakal make basa Sunda santai!", None),
    }
    
    if intent in intent_responses:
        response_text, mode = intent_responses[intent]
        
        if intent.startswith('switch_to_voice') or intent.startswith('switch_to_text'):
            user_data[user_id]['mode'] = mode
        elif intent == 'switch_to_halus':
            user_data[user_id]['language_tone'] = 'halus'
        elif intent == 'switch_to_kasar':
            user_data[user_id]['language_tone'] = 'kasar'
            
        await message.reply_text(response_text, parse_mode=ParseMode.MARKDOWN)
        return True
        
    elif intent.startswith('switch_to_'):
        voice_type = intent.split('_')[-1]  # neneng or nanang
        user_data[user_id]['voice_type'] = voice_type
        voice_emoji = get_voice_emoji(voice_type)
        voice_name = get_voice_name(voice_type)
        
        await message.reply_text(
            f"👩👨 ~Geus pindah ka Suara {voice_name}!~\n\n"
            f"Ayeuna paké suara {voice_emoji} {voice_name}",
            parse_mode=ParseMode.MARKDOWN
        )
        return True
        
    elif intent == 'show_language_options':
        keyboard = InlineKeyboardMarkup([
            [
                InlineKeyboardButton("🎩 Halus", callback_data="lang_halus"),
                InlineKeyboardButton("😎 Kasar", callback_data="lang_kasar")
            ],
            [InlineKeyboardButton("🤖 Otomatis", callback_data="lang_auto")]
        ])
        await message.reply_text("🗣️ *Pilih gaya basa anu dipikahoyong:*", reply_markup=keyboard, parse_mode=ParseMode.MARKDOWN)
        return True
        
    elif intent == 'show_voice_options':
        keyboard = InlineKeyboardMarkup([
            [
                InlineKeyboardButton("👩 Neneng", callback_data="voice_neneng"),
                InlineKeyboardButton("👨 Nanang", callback_data="voice_nanang")
            ]
        ])
        await message.reply_text("🗣️ *Pilih suara anu dipikahoyong:*", reply_markup=keyboard, parse_mode=ParseMode.MARKDOWN)
        return True
    
    return False

# HAPUS "help" dan "bantuan" dari filter karena tidak ada handler khusus
@app.on_message(filters.text & filters.private & ~filters.command(["start", "mode", "bahasa", "suara", "pengaturan"]))
async def handle_text_message(client: Client, message: Message):
    user_id = message.from_user.id
    user_text = message.text
    
    logger.info(f"📨 Teks dari user {user_id}: {user_text}")
    
    init_user_data(user_id)
    auto_mode = user_data[user_id].get('auto_mode', True)
    current_mode = user_data[user_id].get('mode', 'text_to_speech')
    
    # NLP Detection untuk auto mode
    if auto_mode:
        intent, _ = detect_intent_and_mode(user_text)
        if await handle_nlp_intent(message, user_id, intent):
            return

    # Cek mode compatibility
    if current_mode == 'voice_to_voice' and not auto_mode:
        await message.reply_text(
            "🔄 Mode ayeuna Voice-to-Voice tapi anjeun ngirim teks.\nPindah ka Text Mode otomatis?",
            reply_markup=create_mode_selection_keyboard()
        )
        return

    # Process conversation
    await client.send_chat_action(message.chat.id, ChatAction.TYPING)
    
    if auto_mode and current_mode != 'text_to_speech':
        user_data[user_id]['mode'] = 'text_to_speech'

    # Generate & send response
    sundanese_response = chat_in_sundanese(user_text, user_id)
    
    if sundanese_response.startswith('❌'):
        await message.reply_text(sundanese_response)
        return

    await send_voice_response(client, message, sundanese_response, user_data[user_id].get('voice_type', 'neneng'))

@app.on_message(filters.voice & filters.private)
async def handle_voice_message(client: Client, message: Message):
    user_id = message.from_user.id
    logger.info(f"📨 Suara dari user {user_id}")
    
    init_user_data(user_id)
    auto_mode = user_data[user_id].get('auto_mode', True)
    current_mode = user_data[user_id].get('mode', 'voice_to_voice')
    
    # Mode handling
    if auto_mode:
        user_data[user_id]['mode'] = 'voice_to_voice'
    elif current_mode == 'text_to_speech':
        await message.reply_text(
            "🔄 Mode ayeuna Text-to-Speech tapi anjeun ngirim suara.\n\nPindah ka Voice Mode otomatis?",
            reply_markup=create_voice_mode_keyboard()
        )
        return
    
    temp_filename = None
    processing_msg = None
    
    try:
        await client.send_chat_action(message.chat.id, ChatAction.TYPING)
        processing_msg = await message.reply_text("🎧 Ngadangukéun suara anjeun...")
        
        # Download & process voice
        with tempfile.NamedTemporaryFile(suffix='.ogg', delete=False) as temp_file:
            temp_filename = temp_file.name
            
        await client.download_media(message.voice.file_id, temp_filename)
        
        if not os.path.exists(temp_filename) or os.path.getsize(temp_filename) == 0:
            await message.reply_text("❌ Gagal ngunduh suara. Coba deui.")
            return
        
        # Speech to text & generate response
        recognized_text = speech_to_text_indonesian(temp_filename)
        if recognized_text.startswith('❌'):
            await message.reply_text(recognized_text)
            return
        
        sundanese_response = chat_in_sundanese(recognized_text, user_id)
        if sundanese_response.startswith('❌'):
            await message.reply_text(sundanese_response)
            return
        
        # Delete processing message
        try:
            await processing_msg.delete()
        except:
            pass
        
        # Send voice response
        success = await send_voice_response(client, message, sundanese_response, user_data[user_id].get('voice_type', 'neneng'))
        if not success:
            await message.reply_text("❌ Suara teu tiasa dijieun.")
        
    except Exception as e:
        logger.error(f"❌ Error voice processing: {e}")
        await message.reply_text(
            f"❌ Teu tiasa ngolah suara anjeun.\n\n"
            f"Coba deui atawa ketik '/pengaturan' pikeun ngatur ulang."
        )
    finally:
        if temp_filename and os.path.exists(temp_filename):
            try:
                os.remove(temp_filename)
            except Exception as cleanup_error:
                logger.warning(f"Cleanup error: {cleanup_error}")