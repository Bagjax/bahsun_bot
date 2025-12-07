import asyncio
import logging
from pyrogram import idle
from bot import app
from config import logger

from handlers import callbacks
from handlers import commands  
from handlers import messages

async def main():
    try:
        logger.info("🟢 Enhanced Bot MTProto Indonesia-Sunda dengan NLP dimimitian...")
        
        # Start the client
        await app.start()
        
        # Tampilkan info bot
        me = await app.get_me()
        logger.info(f"✅ Bot aktif: {me.first_name} (@{me.username}) - {me.phone_number}")
        print(f"🤖 Enhanced Bot siap: {me.first_name}")
        print(f"🚀 Realtime MTProto aktif!")
        
        # Keep running menggunakan idle() yang diimpor dari pyrogram
        await idle()
        
    except KeyboardInterrupt:
        logger.info("🔴 Bot dihentikan oleh user")
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        await app.stop()
        logger.info("🔴 Enhanced Bot berhenti")

if __name__ == '__main__':
    loop = asyncio.get_event_loop()
    try:
        loop.run_until_complete(main())
    except (KeyboardInterrupt, SystemExit):
        print("🔴 Enhanced Bot dihentikan.")
    finally:
        loop.close()