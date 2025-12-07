import time
import logging
import re
import json
import os
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass
from bot import model, user_data, last_api_call, API_COOLDOWN, GEMINI_API_KEY

logger = logging.getLogger(__name__)

# Configuration constants
class Config:
    MAX_ATTEMPTS = 2
    MAX_CONVERSATION_HISTORY = 5
    RESPONSE_TIMEOUT = 5
    DATASET_PATH = os.path.join('dataset', 'sunda_dataset.json')
    DAILY_ATTEMPTS_LIMIT = 50

@dataclass
class ConversationContext:
    """Data class for conversation context"""
    user_input: str
    conversation_history: List[str]
    user_tone_preference: str
    detected_tone: str

class DatasetManager:
    """Handles dataset loading and management"""
    
    def __init__(self):
        self.dataset = self._load_dataset()
    
    def _load_dataset(self) -> Dict:
        """Load Sundanese dataset from JSON file"""
        try:
            with open(Config.DATASET_PATH, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            logger.error("Dataset file not found! Using minimal fallback dataset.")
            return self._get_fallback_dataset()
        except Exception as e:
            logger.error(f"Error loading dataset: {e}")
            return self._get_fallback_dataset()
    
    def _get_fallback_dataset(self) -> Dict:
        """Minimal fallback dataset if JSON file not found"""
        return {
            "pronouns": {
                "halus": {"saya": "abdi", "anda": "anjeun", "kamu": "anjeun"},
                "kasar": {"saya": "aing", "anda": "maneh", "kamu": "maneh"}
            },
            "verbs": {
                "halus": {"bantu": "bantosan", "bisa": "tiasa"},
                "kasar": {"bantu": "bantu", "bisa": "bisa"}
            },
            "mandatory_differences": {
                "halus_only": ["abdi", "anjeun", "tiasa", "bantosan", "henteu", "parantos"],
                "kasar_only": ["aing", "maneh", "bisa", "teu", "geus"]
            }
        }
    
    def get_mandatory_words(self, tone: str) -> List[str]:
        """Get mandatory words that MUST appear for each tone"""
        mandatory = self.dataset.get('mandatory_differences', {})
        if tone == 'halus':
            return mandatory.get('halus_only', ["abdi", "anjeun", "tiasa", "bantosan", "henteu", "parantos"])
        else:
            return mandatory.get('kasar_only', ["aing", "maneh", "bisa", "teu", "geus"])
    
    def get_forbidden_words(self, tone: str) -> List[str]:
        """Get words that are FORBIDDEN for each tone"""
        mandatory = self.dataset.get('mandatory_differences', {})
        if tone == 'halus':
            return mandatory.get('kasar_only', ["aing", "maneh", "teu nyaho", "geus"])
        else:
            return mandatory.get('halus_only', ["abdi", "anjeun", "tiasa", "bantosan", "henteu", "parantos"])

class ToneDetector:
    """Handles language tone detection"""
    
    def __init__(self, dataset_manager: DatasetManager):
        self.dataset_manager = dataset_manager
        # Intent detection patterns for better understanding
        self.intent_patterns = {
            'question': ['apa', 'bagaimana', 'kenapa', 'dimana', 'kapan', 'siapa', 'naon', 'kumaha', 'iraha', '?'],
            'request_help': ['bantu', 'tolong', 'bisa', 'minta', 'help', 'bantosan'],
            'greeting': ['hai', 'halo', 'selamat', 'sampurasun', 'wilujeng'],
            'purchase_inquiry': ['beli', 'beliin', 'pesan', 'order', 'tuku'],
            'solution_seeking': ['solusi', 'saran', 'cara', 'gimana', 'advice', 'tips'],
            'casual_chat': ['cerita', 'curhat', 'ngobrol', 'chat'],
            'gratitude': ['terima kasih', 'makasih', 'thanks', 'nuhun']
        }
    
    def detect_intent(self, user_input: str) -> str:
        """Detect user's primary intent"""
        user_input_lower = user_input.lower()
        
        # Count pattern matches for each intent
        intent_scores = {}
        for intent, patterns in self.intent_patterns.items():
            score = sum(1 for pattern in patterns if pattern in user_input_lower)
            intent_scores[intent] = score
        
        # Return the intent with highest score
        if intent_scores and max(intent_scores.values()) > 0:
            return max(intent_scores, key=intent_scores.get)
        return 'general_chat'
    
    def detect_language_tone(self, text: str, conversation_context: str = "") -> str:
        """Deteksi apakah konteks kalimat cocok untuk bahasa Sunda halus atau kasar"""
        dataset = self.dataset_manager.dataset
        formal_indicators = dataset.get('context_patterns', {}).get('formal_indicators', [])
        informal_indicators = dataset.get('context_patterns', {}).get('informal_indicators', [])
        
        full_text = (text + " " + conversation_context).lower()
        
        formal_score = sum(1 for word in formal_indicators if word in full_text)
        informal_score = sum(1 for word in informal_indicators if word in full_text)
        
        if formal_score > informal_score:
            return 'halus'
        elif informal_score > formal_score:
            return 'kasar'
        
        # Default berdasarkan panjang kalimat (kalimat panjang cenderung formal)
        return 'halus' if len(text.split()) > 8 else 'kasar'
    
    def detect_input_language(self, text: str) -> str:
        """Deteksi apakah input dalam bahasa Indonesia atau Sunda"""
        sundanese_indicators = [
            'kumaha', 'naon', 'dimana', 'iraha', 'saha', 'nuhun', 'punten', 'hapunten',
            'wilujeng', 'damang', 'abdi', 'anjeun', 'téh', 'mah', 'euy', 'weh',
            'atos', 'kénéh', 'parantos', 'sampurasun', 'ram-pes', 'maneh', 'aing'
        ]
        
        text_lower = text.lower()
        sundanese_count = sum(1 for word in sundanese_indicators if word in text_lower)
        
        return 'sundanese' if sundanese_count >= 2 else 'indonesian'

class ResponseValidator:
    """Handles response validation"""
    
    def __init__(self, dataset_manager: DatasetManager):
        self.dataset_manager = dataset_manager
    
    def validate_tone_consistency(self, response: str, expected_tone: str) -> bool:
        """Enhanced validation with stricter rules"""
        response_lower = response.lower()
        
        mandatory_words = self.dataset_manager.get_mandatory_words(expected_tone)
        forbidden_words = self.dataset_manager.get_forbidden_words(expected_tone)
        
        mandatory_found = [word for word in mandatory_words if word in response_lower]
        forbidden_found = [word for word in forbidden_words if word in response_lower]
        
        logger.info(f"🔍 Validation for {expected_tone}:")
        logger.info(f"   ✅ Mandatory found: {mandatory_found}")
        logger.info(f"   ❌ Forbidden found: {forbidden_found}")
        
        # Strict validation rules
        if expected_tone == 'halus':
            is_valid = len(mandatory_found) >= 1 and len(forbidden_found) == 0
        else:  # kasar
            is_valid = len(mandatory_found) >= 1 and len(forbidden_found) <= 1
        
        logger.info(f"   🎯 Validation result: {is_valid}")
        return is_valid
    
    def is_translation_like(self, user_input: str, response: str) -> bool:
        """Check if response is just a translation rather than conversational"""
        
        user_input_lower = user_input.lower().strip()
        response_lower = response.lower().strip()
        
        # Translation patterns to detect
        translation_indicators = [
            # Simple questions with direct translation pattern
            (user_input_lower in ['bisa bantu saya?', 'bisa bantu saya', 'bisa bantu'] and 
             response_lower in ['anjeun tiasa bantosan abdi?', 'maneh bisa ngabantu aing?']),
            
            # Purchase inquiry direct translations
            (user_input_lower.startswith(('beliin', 'beli')) and 
             response_lower.startswith(('anjeun tiasa', 'maneh bisa')) and
             'mesen' in response_lower),
            
            # Similar word count with no helpful context
            (len(user_input.split()) == len(response.split()) and 
             len(user_input.split()) <= 5 and
             '?' in user_input and response.endswith('?')),
        ]
        
        return any(translation_indicators)

class QuotaManager:
    """Handles API quota and rate limiting"""
    
    @staticmethod
    def check_api_quota_status(user_id: Optional[str] = None) -> bool:
        """Check if API quota is exhausted based on recent errors"""
        if not user_id:
            return False
            
        error_history = user_data.get(user_id, {}).get('api_errors', [])
        recent_errors = [err for err in error_history if time.time() - err['timestamp'] < 3600]
        
        quota_errors = [err for err in recent_errors if 'quota' in err.get('message', '').lower()]
        return len(quota_errors) >= 3
    
    @staticmethod
    def log_api_error(user_id: Optional[str], error_message: str):
        """Log API error untuk tracking quota"""
        if not user_id:
            return
            
        if user_id not in user_data:
            user_data[user_id] = {}
            
        if 'api_errors' not in user_data[user_id]:
            user_data[user_id]['api_errors'] = []
            
        user_data[user_id]['api_errors'].append({
            'timestamp': time.time(),
            'message': str(error_message)
        })
        
        # Batasi history error
        if len(user_data[user_id]['api_errors']) > 10:
            user_data[user_id]['api_errors'] = user_data[user_id]['api_errors'][-10:]
    
    @staticmethod
    def increment_daily_attempts(user_id: Optional[str]):
        """Increment daily attempts counter"""
        if not user_id:
            return
            
        if user_id not in user_data:
            user_data[user_id] = {}
            
        current_day = time.strftime("%Y-%m-%d")
        if user_data[user_id].get('last_attempt_date') != current_day:
            user_data[user_id]['daily_attempts'] = 0
            user_data[user_id]['last_attempt_date'] = current_day
            
        user_data[user_id]['daily_attempts'] = user_data[user_id].get('daily_attempts', 0) + 1

class ResponseGenerator:
    """Handles response generation with various fallbacks"""
    
    def __init__(self, dataset_manager: DatasetManager):
        self.dataset_manager = dataset_manager
    
    def get_quick_response(self, user_input: str, tone: str = 'halus', intent: str = 'general_chat') -> Optional[str]:
        """Get contextual quick response based on intent"""
        user_input_clean = user_input.lower().strip()
        
        # Enhanced contextual quick responses
        contextual_responses = {
            'halus': {
                'request_help': {
                    'bisa bantu': 'Muhun, abdi kersa ngabantosan anjeun. Naon masalah anu anjeun hadapi?',
                    'bisa bantu saya': 'Tiasa pisan! Aya naon anu kedah dipendakan? Abdi siap ngabantosan.',
                    'tolong bantu': 'Muhun, abdi kersa pisan ngabantosan anjeun. Kumaha masalahna?',
                    'minta bantuan': 'Tiasa pisan! Naon anu tiasa abdi bantosan kanggo anjeun?'
                },
                'purchase_inquiry': {
                    'beli': 'Hapunten, abdi mah asisten AI, henteu tiasa ngajual atawa meuli barang. Tapi upami peryogi informasi, abdi kersa ngabantosan!',
                    'beliin': 'Waduh, abdi mah henteu tiasa meuli barang fisik soalna abdi asisten digital. Naon informasi anu anjeun peryogikeun?',
                    'pesan': 'Punten, abdi henteu tiasa ngalakukeun pesenan fisik. Tapi abdi tiasa ngabantosan informasi séjénna.'
                },
                'solution_seeking': {
                    'saran': 'Abdi kersa masihan saran! Naon masalah anu anjeun hadapi? Cik dicaritakeun langkung rinci.',
                    'solusi': 'Muhun, hayu urang calik bareng. Naon situasina? Abdi kersa ngabantosan milarian solusi anu pas.',
                    'cara': 'Tiasa pisan! Naon anu badé dilakukeun? Abdi tiasa ngabantosan milarian cara anu pangsaéna.'
                },
                'greeting': {
                    'halo': 'Wilujeng tepang! Kumaha damang anjeun? Aya naon anu tiasa abdi bantosan anjeun?',
                    'hai': 'Wilujeng tepang! Naon anu tiasa abdi bantosan anjeun?',
                    'selamat pagi': 'Wilujeng énjing! Kumaha saré anjeun tadi wengi?',
                    'selamat siang': 'Wilujeng tengah dinten! Parantos tuang?',
                    'sampurasun': 'Ram-pes! Kumaha damang?'
                }
            },
            'kasar': {
                'request_help': {
                    'bisa bantu': 'Bisa atuh! Aya naon? Ceritain deh masalahna.',
                    'bisa bantu saya': 'Iya bisa! Naon nu perlu dibantu? Kumaha masalahna?',
                    'tolong bantu': 'Oke, aing bisa bantu. Naon masalahna téh?',
                    'minta bantuan': 'Bisa lah! Naon nu bisa dibantu?'
                },
                'purchase_inquiry': {
                    'beli': 'Aduh, aing mah AI assistant, teu bisa ngajual atawa meuli barang. Tapi kalo butuh info, aing bisa bantu!',
                    'beliin': 'Waduh, aing kan AI, teu bisa meuli barang beneran. Tapi kalo butuh info apapun, bilang weh!',
                    'pesan': 'Maaf ya, aing teu bisa pesenan fisik. Tapi info-info séjén mah aing bisa bantu!'
                },
                'solution_seeking': {
                    'saran': 'Oke, aing bisa ngasih saran! Ceritain dulu masalahna kumaha.',
                    'solusi': 'Siap! Naon masalahna? Hayu urang pikiran bareng solusinya.',
                    'cara': 'Bisa! Naon nu mau dilakuin? Aing bantu cariin cara nu terbaik.'
                },
                'greeting': {
                    'halo': 'Halo euy! Kumaha kabar maneh? Aya nu bisa dibantu?',
                    'hai': 'Hai! Aya nu bisa dibantu?',
                    'selamat pagi': 'Énjing! Geus hudang panjang?',
                    'selamat siang': 'Siang! Geus dahar buleudan?',
                    'sampurasun': 'Ram-pes! Kumaha kabar?'
                }
            }
        }
        
        # Check intent-specific responses first
        if intent in contextual_responses[tone]:
            for pattern, response in contextual_responses[tone][intent].items():
                if pattern in user_input_clean:
                    return response
        
        # Fallback to general responses
        general_responses = {
            'halus': {
                'apa kabar': 'Alhamdulillah damang. Anjeun kumaha?',
                'terima kasih': 'Sami-sami. Aya deui anu tiasa abdi bantosan?',
            },
            'kasar': {
                'apa kabar': 'Damang weh. Ai maneh kumaha?',
                'terima kasih': 'Sami-sami lah. Aya deui?',
            }
        }
        
        for pattern, response in general_responses[tone].items():
            if pattern in user_input_clean:
                return response
        
        return None
    
    def get_fallback_response(self, tone: str, user_input: str, intent: str = 'general_chat') -> str:
        """Enhanced fallback with intent awareness"""
        
        intent_fallbacks = {
            'halus': {
                'question': "Hapunten, abdi rada bingung sareng patarosan anjeun. Tiasa dijelaskeun deui langkung rinci?",
                'request_help': "Muhun, abdi kersa ngabantosan! Tapi anjeun kedah ngajelaskeun heula naon anu diperyogikeun?",
                'purchase_inquiry': "Hapunten, abdi asisten digital, henteu tiasa ngajual atawa meuli. Tapi upami peryogi informasi, abdi siap ngabantosan!",
                'solution_seeking': "Abdi kersa ngabantosan milarian solusi! Tapi kedah terang heula naon masalahna?",
                'greeting': "Wilujeng tepang! Kumaha damang anjeun? Aya naon anu tiasa abdi bantosan?",
                'casual_chat': "Punten, abdi henteu terang pisan maksud anjeun. Tiasa dijelaskeun langkung jelas?",
                'gratitude': "Sami-sami! Mudah-mudahan mangpaat kanggo anjeun.",
                'general_chat': "Hapunten, abdi henteu terang pisan maksud anjeun. Tiasa dijelaskeun ku cara séjén?"
            },
            'kasar': {
                'question': "Maaf, aing rada bingung sama pertanyaan maneh. Bisa dijelasin lagi?",
                'request_help': "Oke, aing mau bantu! Tapi ceritain dulu naon nu perlu dibantu?",
                'purchase_inquiry': "Aduh, aing mah AI assistant, teu bisa jual-beli barang. Tapi kalo butuh info, aing bisa bantu!",
                'solution_seeking': "Aing bisa bantu cariin solusi! Tapi ceritain dulu masalahna kumaha?",
                'greeting': "Hai! Kumaha atuh maneh? Aya nu bisa dibantu?",
                'casual_chat': "Maaf, aing kurang ngerti maksud maneh. Bisa diomongkeun lagi?",
                'gratitude': "Iya, sama-sama! Mudah-mudahan mangpaat.",
                'general_chat': "Maaf, aing kurang ngerti maksud maneh. Bisa diomongkeun lagi?"
            }
        }
        
        return intent_fallbacks[tone].get(intent, intent_fallbacks[tone]['general_chat'])
    
    def get_quota_exhausted_response(self, tone: str, user_id: Optional[str] = None) -> str:
        """Response khusus ketika kuota API Gemini habis"""
        user_attempts = user_data.get(user_id, {}).get('daily_attempts', 0) if user_id else 3
        
        quota_responses = {
            'halus': {
                'first_warning': "Punten, aya naon anu abdi bisa bantosan?",
                'after_multiple_attempts': "Punten, abdi teu tiasa heula ngabantosan soalna tos seuep kuota requestna"
            },
            'kasar': {
                'first_warning': "Iya, aya naon nu bisa dibantuan ku aing?",
                'after_multiple_attempts': "Aduh, cigana aing teu bisa ngabantuan heula soalna beulak kuota requestna"
            }
        }
        
        if user_attempts >= 3:
            return quota_responses[tone]['after_multiple_attempts']
        else:
            return quota_responses[tone]['first_warning']

class PromptBuilder:
    """Handles prompt creation for AI model"""
    
    def __init__(self, dataset_manager: DatasetManager):
        self.dataset_manager = dataset_manager
    
    def create_enhanced_prompt(self, text: str, tone: str, intent: str, conversation_context: str = "") -> str:
        """Create context-aware conversational prompt"""
        
        # Base personality for each tone
        personality_context = {
            'halus': "Anjeun mangrupikeun asisten anu sopan, hormat, sarta ngabantosan. Anjeun nganggo basa Sunda halus sareng resep ngabantosan jalma ku cara anu sopan.",
            'kasar': "Maneh teh sobat akrab nu santai, ramah, jeung gampang diajak ngobrol. Maneh make basa Sunda akrab jeung seneng ngabantu ku cara nu santai."
        }
        
        # Intent-specific instructions
        intent_instructions = {
            'question': "Jawab pertanyaan user dengan informative dan helpful. Berikan penjelasan yang jelas.",
            'request_help': "User minta bantuan. Tanyakan lebih detail apa yang dibutuhkan dan tawarkan solusi konkret.",
            'purchase_inquiry': "User bertanya tentang membeli sesuatu. Jelaskan bahwa kamu adalah AI assistant, bukan penjual. Tawarkan bantuan informasi terkait.",
            'solution_seeking': "User mencari solusi atau saran. Berikan advice yang praktis dan berguna sesuai konteksnya.",
            'greeting': "Respon dengan ramah dan tanyakan apa yang bisa dibantu.",
            'casual_chat': "Engage dalam percakapan santai, tanyakan follow-up yang relevan.",
            'gratitude': "Terima dengan sopan dan tanyakan apakah masih ada yang bisa dibantu.",
            'general_chat': "Respon sesuai konteks percakapan dengan natural dan helpful."
        }
        
        context_prompt = ""
        if conversation_context:
            context_prompt = f"\nKonteks percakapan sebelumnya: {conversation_context}\n"
        
        mandatory_words = ", ".join(self.dataset_manager.get_mandatory_words(tone))
        forbidden_words = ", ".join(self.dataset_manager.get_forbidden_words(tone))
        
        tone_instruction = "SOPAN dan FORMAL dengan hormat tinggi" if tone == 'halus' else "SANTAI dan AKRAB seperti teman dekat"
        opposite_tone = "kasar" if tone == 'halus' else "halus"

        prompt = f"""KARAKTER: {personality_context[tone]}

SITUASI: User berkata "{text}"
INTENT: {intent_instructions.get(intent, intent_instructions['general_chat'])}

{context_prompt}

ATURAN BAHASA SUNDA {tone.upper()}:
1. WAJIB gunakan minimal 1-2 kata dari: {mandatory_words}
2. DILARANG TOTAL gunakan kata: {forbidden_words}
3. Gaya bicara: {tone_instruction}
4. 100% bahasa Sunda murni - NO campuran Indonesia!

PENTING: Fokus pada RESPONS YANG RELEVAN dan HELPFUL, bukan sekedar translation!

CONTOH RESPONS YANG BAIK vs BURUK:

❌ BURUK (Translation-like):
User: "Bisa bantu saya?" → "Anjeun tiasa bantosan abdi?"
User: "Beliin mie?" → "Anjeun tiasa pang mesen mi?"

✅ BAIK (Conversational):
User: "Bisa bantu saya?" → "Muhun, aya naon nu tiasa abdi bantosan? Kumaha masalahna?"
User: "Beliin mie?" → "Waduh, abdi mah asisten AI, teu bisa meuli nu nyata. Tapi lamun butuh info tempat mi nu enak, abdi tiasa ngabantosan!"

VALIDASI KETAT:
- Jika ada 1 kata {opposite_tone} saja = GAGAL TOTAL
- Harus ada minimal 1 kata khas {tone.upper()}
- Harus terdengar {tone_instruction}
- Harus HELPFUL dan CONVERSATIONAL

Respons natural sareng helpful (BUKAN translation):"""
        
        return prompt

class TextProcessor:
    """Handles text processing and cleaning"""
    
    @staticmethod
    def clean_ai_response(response: str) -> str:
        """Clean AI response more thoroughly"""
        lines = response.split('\n')
        cleaned_lines = []
        
        for line in lines:
            line = line.strip()
            prefixes_to_remove = [
                'jawaban:', 'response:', 'bot:', 'halus:', 'kasar:', 
                'sundanese:', 'sunda:', 'result:', 'output:', 'respon:'
            ]
            
            for prefix in prefixes_to_remove:
                if line.lower().startswith(prefix):
                    line = line[len(prefix):].strip()
            
            line = line.replace('**', '').replace('*', '').strip()
            line = re.sub(r'^["\']|["\']$', '', line)
            
            if line and not line.lower().startswith(('note:', 'catatan:', 'keterangan:', 'penjelasan:')):
                cleaned_lines.append(line)
        
        result = ' '.join(cleaned_lines) if cleaned_lines else response.strip()
        return result

class ConversationManager:
    """Manages conversation history and context"""
    
    @staticmethod
    def get_conversation_context(user_id: Optional[str], limit: int = 3) -> str:
        """Ambil konteks percakapan terakhir untuk continuity"""
        if not user_id or user_id not in user_data:
            return ""
        
        history = user_data[user_id].get('conversation_history', [])
        if not history:
            return ""
        
        recent_context = history[-limit:]
        context_text = " ".join([f"{item['user']}: {item['response']}" for item in recent_context])
        return context_text
    
    @staticmethod
    def save_conversation(user_id: Optional[str], user_input: str, bot_response: str):
        """Simpan percakapan ke history untuk konteks"""
        if not user_id:
            return
            
        if user_id not in user_data:
            user_data[user_id] = {'conversation_history': []}
        
        if 'conversation_history' not in user_data[user_id]:
            user_data[user_id]['conversation_history'] = []
        
        user_data[user_id]['conversation_history'].append({
            'user': user_input,
            'response': bot_response,
            'timestamp': time.time()
        })
        
        # Batasi history maksimal
        if len(user_data[user_id]['conversation_history']) > Config.MAX_CONVERSATION_HISTORY:
            user_data[user_id]['conversation_history'] = user_data[user_id]['conversation_history'][-Config.MAX_CONVERSATION_HISTORY:]

class SundaneseConversationEngine:
    """Main conversation engine for Sundanese AI Chatbot"""
    
    def __init__(self):
        self.dataset_manager = DatasetManager()
        self.tone_detector = ToneDetector(self.dataset_manager)
        self.validator = ResponseValidator(self.dataset_manager)
        self.response_generator = ResponseGenerator(self.dataset_manager)
        self.prompt_builder = PromptBuilder(self.dataset_manager)
        self.text_processor = TextProcessor()
    
    def generate_ai_response(self, user_input: str, tone: str, intent: str, conversation_context: str = "", user_id: Optional[str] = None) -> str:
        """Generate AI response with enhanced error handling and validation"""
        
        # Check if quota is already exhausted
        if QuotaManager.check_api_quota_status(user_id):
            logger.warning(f"🚫 API quota exhausted for user {user_id}")
            return self.response_generator.get_quota_exhausted_response(tone, user_id)
        
        for attempt in range(Config.MAX_ATTEMPTS):
            try:
                prompt = self.prompt_builder.create_enhanced_prompt(user_input, tone, intent, conversation_context)
                
                if attempt > 0:
                    prompt += f"\n\nPENTING: Percobaan ke-{attempt+1}! Response sebelumnya GAGAL karena tidak cukup {tone.upper()} atau terlalu seperti translation!"
                    prompt += f"\nWAJIB gunakan kata: {', '.join(self.dataset_manager.get_mandatory_words(tone))}"
                    prompt += f"\nDILARANG gunakan kata: {', '.join(self.dataset_manager.get_forbidden_words(tone))}"
                    prompt += "\nHINDARI respons yang terkesan seperti translation! Berikan respons CONVERSATIONAL!"
                
                logger.info(f"🤖 Generating AI response (attempt {attempt+1}) for {tone} with intent: {intent}")
                
                QuotaManager.increment_daily_attempts(user_id)
                
                response = model.generate_content(prompt)
                
                if user_id:
                    last_api_call[user_id] = time.time()
                
                cleaned_response = self.text_processor.clean_ai_response(response.text.strip())
                
                if not cleaned_response.strip():
                    logger.warning(f"Empty response on attempt {attempt+1}")
                    continue
                
                logger.info(f"🧹 Cleaned response: {cleaned_response}")
                
                # Enhanced validation: check both tone consistency and translation-like pattern
                if self.validator.validate_tone_consistency(cleaned_response, tone):
                    # Additional check: avoid translation-like responses
                    if not self.validator.is_translation_like(user_input, cleaned_response):
                        logger.info(f"✅ Valid conversational {tone} response generated: {cleaned_response}")
                        return cleaned_response
                    else:
                        logger.warning(f"⚠️ Attempt {attempt+1} seems like translation, retrying...")
                        continue
                else:
                    logger.warning(f"⚠️ Attempt {attempt+1} failed tone validation for {tone}")
                    if attempt < Config.MAX_ATTEMPTS - 1:
                        continue
                    else:
                        logger.error(f"❌ All attempts failed, using enhanced fallback")
                        return self.response_generator.get_fallback_response(tone, user_input, intent)
                        
            except Exception as e:
                error_message = str(e).lower()
                
                QuotaManager.log_api_error(user_id, str(e))
                
                if any(keyword in error_message for keyword in ['quota', 'rate limit', 'limit exceeded', 'too many requests']):
                    logger.error(f"🚫 API Quota/Rate limit exceeded: {e}")
                    return self.response_generator.get_quota_exhausted_response(tone, user_id)
                
                logger.error(f"Error in attempt {attempt+1}: {e}")
                continue
        
        logger.warning(f"🔥 Using enhanced fallback for {tone} with intent {intent}")
        return self.response_generator.get_fallback_response(tone, user_input, intent)
    
    def chat(self, user_input: str, user_id: Optional[str] = None) -> str:
        """Main chat function with enhanced tone differentiation and intent awareness"""
        
        # Rate limiting per user
        if user_id and user_id in last_api_call:
            time_since_last = time.time() - last_api_call[user_id]
            if time_since_last < API_COOLDOWN:
                return f"⏳ Sabar heula, tunggu {API_COOLDOWN - int(time_since_last)} detik."
        
        # Detect intent first - this is key for better responses
        intent = self.tone_detector.detect_intent(user_input)
        
        # Detect input language and tone
        input_language = self.tone_detector.detect_input_language(user_input)
        conversation_context = ConversationManager.get_conversation_context(user_id)
        
        # Get user language preference
        user_lang_tone = user_data.get(user_id, {}).get('language_tone', 'auto')
        
        # Determine language tone
        if user_lang_tone == 'auto':
            language_tone = self.tone_detector.detect_language_tone(user_input, conversation_context)
        else:
            language_tone = user_lang_tone
        
        logger.info(f"🎯 Target tone: {language_tone}, Intent: {intent} for user {user_id}")
        logger.info(f"🔍 Input: {user_input}")
        
        # Try contextual quick response first
        quick_response = self.response_generator.get_quick_response(user_input, language_tone, intent)
        if quick_response:
            logger.info(f"⚡ Contextual quick response used: {quick_response}")
            ConversationManager.save_conversation(user_id, user_input, quick_response)
            return quick_response
        
        # Generate AI response with intent awareness
        final_response = self.generate_ai_response(
            user_input, language_tone, intent, conversation_context, user_id
        )
        
        # Final validation before returning
        if not self.validator.validate_tone_consistency(final_response, language_tone):
            logger.warning(f"⚠️ Final response still invalid for {language_tone}, using enhanced fallback")
            final_response = self.response_generator.get_fallback_response(language_tone, user_input, intent)
        
        # Save conversation to history
        ConversationManager.save_conversation(user_id, user_input, final_response)
        
        logger.info(f"✅ Final {language_tone} response with intent {intent}: {final_response}")
        return final_response

# Initialize conversation engine
conversation_engine = SundaneseConversationEngine()

# Backward compatibility functions
def chat_in_sundanese(user_input: str, user_id: Optional[str] = None) -> str:
    """Backward compatibility wrapper"""
    return conversation_engine.chat(user_input, user_id)

def translate_to_sundanese(text: str, user_id: Optional[str] = None) -> str:
    """Legacy function untuk backward compatibility"""
    return conversation_engine.chat(text, user_id)

def detect_language_tone(text: str, conversation_context: str = "") -> str:
    """Backward compatibility wrapper"""
    return conversation_engine.tone_detector.detect_language_tone(text, conversation_context)

def detect_input_language(text: str) -> str:
    """Backward compatibility wrapper"""
    return conversation_engine.tone_detector.detect_input_language(text)

def get_conversation_context(user_id: Optional[str], limit: int = 3) -> str:
    """Backward compatibility wrapper"""
    return ConversationManager.get_conversation_context(user_id, limit)

def save_conversation(user_id: Optional[str], user_input: str, bot_response: str):
    """Backward compatibility wrapper"""
    ConversationManager.save_conversation(user_id, user_input, bot_response)

# Enhanced Test functions
def test_tone_differences():
    """Test untuk memastikan perbedaan tone jelas"""
    test_inputs = [
        "Hai, bisa bantu saya?",
        "Apa kabar?", 
        "Terima kasih banyak",
        "Saya tidak tahu",
        "Sudah selesai",
        "Beliin mie dong",
        "Gimana caranya?",
        "Minta saran dong"
    ]
    
    print("=" * 80)
    print("DEBUG TEST - PERBEDAAN BAHASA SUNDA HALUS vs KASAR + INTENT")
    print("=" * 80)
    
    # Initialize test users
    user_data["test_halus"] = {"language_tone": "halus"}
    user_data["test_kasar"] = {"language_tone": "kasar"}
    
    for input_text in test_inputs:
        print(f"\n🎯 INPUT: {input_text}")
        intent = conversation_engine.tone_detector.detect_intent(input_text)
        print(f"🔍 DETECTED INTENT: {intent}")
        print("-" * 50)
        
        # Test halus
        response_halus = chat_in_sundanese(input_text, user_id="test_halus")
        
        # Test kasar  
        response_kasar = chat_in_sundanese(input_text, user_id="test_kasar")
        
        print(f"🎩 HALUS:  {response_halus}")
        print(f"😎 KASAR:  {response_kasar}")
        
        # Check differences
        if response_halus.lower() != response_kasar.lower():
            print("✅ BERBEDA - Good!")
            
            # Check for tone-specific words
            halus_words = conversation_engine.dataset_manager.get_mandatory_words('halus')
            kasar_words = conversation_engine.dataset_manager.get_mandatory_words('kasar')
            
            halus_found = [word for word in halus_words if word in response_halus.lower()]
            kasar_found = [word for word in kasar_words if word in response_kasar.lower()]
            
            if halus_found:
                print(f"  🎩 Kata halus terdeteksi: {', '.join(halus_found)}")
            if kasar_found:
                print(f"  😎 Kata kasar terdeteksi: {', '.join(kasar_found)}")
                
            # Check if responses seem conversational (not translation-like)
            halus_is_translation = conversation_engine.validator.is_translation_like(input_text, response_halus)
            kasar_is_translation = conversation_engine.validator.is_translation_like(input_text, response_kasar)
            
            print(f"  🔄 Halus translation-like: {'❌ YES' if halus_is_translation else '✅ NO'}")
            print(f"  🔄 Kasar translation-like: {'❌ YES' if kasar_is_translation else '✅ NO'}")
        else:
            print("❌ SAMA - Perlu perbaikan!")

def debug_validation_function():
    """Test validation function specifically"""
    test_responses = [
        ("Wilujeng tepang! Aya naon anu tiasa abdi bantosan anjeun?", "halus"),
        ("Hai! Aya nu bisa dibantu?", "kasar"),
        ("Abdi henteu terang, hapunten", "halus"), 
        ("Aing teu nyaho", "kasar"),
        # Test translation-like responses
        ("Anjeun tiasa bantosan abdi?", "halus"),  # This should be flagged as translation-like
        ("Maneh bisa ngabantu aing?", "kasar"),   # This should be flagged as translation-like
    ]
    
    print("\n" + "=" * 60)
    print("DEBUG VALIDATION FUNCTION")
    print("=" * 60)
    
    for response, expected_tone in test_responses:
        is_valid = conversation_engine.validator.validate_tone_consistency(response, expected_tone)
        is_translation = conversation_engine.validator.is_translation_like("Bisa bantu saya?", response)
        
        print(f"\n🔍 Response: {response}")
        print(f"🎯 Expected: {expected_tone}")
        print(f"✅ Tone Valid: {is_valid}")
        print(f"🔄 Translation-like: {'❌ YES' if is_translation else '✅ NO'}")
        
        if not is_valid or is_translation:
            print("⚠️ NEEDS IMPROVEMENT!")

def test_intent_detection():
    """Test intent detection accuracy"""
    test_cases = [
        ("Bisa bantu saya?", "request_help"),
        ("Beliin mie dong", "purchase_inquiry"),
        ("Gimana caranya?", "solution_seeking"),
        ("Hai, apa kabar?", "greeting"),
        ("Terima kasih banyak", "gratitude"),
        ("Kenapa begitu?", "question"),
        ("Cerita dong", "casual_chat")
    ]
    
    print("\n" + "=" * 60)
    print("🧪 TEST INTENT DETECTION")
    print("=" * 60)
    
    for text, expected_intent in test_cases:
        detected_intent = conversation_engine.tone_detector.detect_intent(text)
        is_correct = detected_intent == expected_intent
        
        print(f"\n📝 Input: {text}")
        print(f"🎯 Expected: {expected_intent}")
        print(f"🔍 Detected: {detected_intent}")
        print(f"{'✅ CORRECT' if is_correct else '❌ WRONG'}")

def test_contextual_responses():
    """Test contextual quick responses"""
    test_cases = [
        ("Bisa bantu saya?", "halus", "request_help"),
        ("Beliin mie dong", "kasar", "purchase_inquiry"),
        ("Minta saran dong", "halus", "solution_seeking"),
        ("Hai", "kasar", "greeting")
    ]
    
    print("\n" + "=" * 60)
    print("🧪 TEST CONTEXTUAL RESPONSES")
    print("=" * 60)
    
    for text, tone, intent in test_cases:
        response = conversation_engine.response_generator.get_quick_response(text, tone, intent)
        
        print(f"\n📝 Input: {text}")
        print(f"🎭 Tone: {tone} | Intent: {intent}")
        print(f"💬 Response: {response}")
        
        if response:
            is_translation = conversation_engine.validator.is_translation_like(text, response)
            print(f"🔄 Translation-like: {'❌ YES' if is_translation else '✅ NO'}")
        else:
            print("⚠️ No quick response found")

if __name__ == "__main__":
    # Test the enhanced conversation engine
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    test_tone_differences()
    debug_validation_function()
    test_intent_detection()
    test_contextual_responses()