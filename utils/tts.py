import asyncio
import logging
import tempfile
import os
import requests
import json
import re
from typing import Optional, Dict, List, Tuple, Union
from dataclasses import dataclass
from gtts import gTTS
from config import PYDUB_AVAILABLE, GEMINI_API_KEY

if PYDUB_AVAILABLE:
    from pydub import AudioSegment
    from pydub.effects import normalize, low_pass_filter, high_pass_filter

import google.generativeai as genai

logger = logging.getLogger(__name__)

# Configuration constants
class TTSConfig:
    DATASET_PATH = os.path.join('dataset', 'sunda_dataset.json')
    DEFAULT_AUDIO_FORMAT = 'ogg'
    DEFAULT_CODEC = 'libopus'
    DEFAULT_SAMPLE_RATE = 48000
    TEMP_FILE_SUFFIX = '_temp.mp3'
    REQUEST_TIMEOUT = 10

@dataclass
class VoiceProfile:
    """Voice profile configuration"""
    name: str
    emoji: str
    character: str
    traits: str
    pitch_adjustment: float
    speed_multiplier: float
    filter_params: Dict

# Voice profiles configuration
VOICE_PROFILES = {
    'neneng': VoiceProfile(
        name='Neneng',
        emoji='👩‍🦰',
        character='Istri',
        traits='',
        pitch_adjustment=0.10,
        speed_multiplier=1.15,
        filter_params={
            'low_pass': 5000,
            'high_pass': 70,
            'volume_boost': 2.0,
            'compression_threshold': -20.0,
            'compression_ratio': 1.5
        }
    ),
    'nanang': VoiceProfile(
        name='Nanang',
        emoji='👨‍🦱',
        character='Pameget',
        traits='',
        pitch_adjustment=-0.35,
        speed_multiplier=1.45,
        filter_params={
            'low_pass': 6500,
            'high_pass': 60,
            'volume_boost': 2.5,
            'compression_threshold': -18.0,
            'compression_ratio': 1.8
        }
    )
}

class GeminiManager:
    """Manages Gemini AI initialization and calls"""
    
    def __init__(self):
        self.model = None
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize Gemini model"""
        if GEMINI_API_KEY:
            try:
                genai.configure(api_key=GEMINI_API_KEY)
                self.model = genai.GenerativeModel('gemini-2.5-flash')
                logger.info("Gemini model initialized successfully")
            except Exception as e:
                logger.warning(f"Failed to initialize Gemini: {e}")
                self.model = None
        else:
            logger.warning("GEMINI_API_KEY not provided")
    
    def is_available(self) -> bool:
        """Check if Gemini is available"""
        return self.model is not None
    
    def generate_content(self, prompt: str, **kwargs) -> str:
        """Generate content using Gemini"""
        if not self.model:
            raise Exception("Gemini model not available")
        
        response = self.model.generate_content(
            prompt,
            request_options={"timeout": kwargs.get('timeout', TTSConfig.REQUEST_TIMEOUT)}
        )
        return response.text

class DatasetManager:
    """Handles Sunda dataset loading and management for TTS"""
    
    def __init__(self):
        self.dataset = self._load_dataset()
    
    def _load_dataset(self) -> Dict:
        """Load Sundanese dataset from JSON file"""
        try:
            with open(TTSConfig.DATASET_PATH, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            logger.error("Dataset file not found! Using minimal fallback dataset.")
            return self._get_fallback_dataset()
        except Exception as e:
            logger.error(f"Error loading dataset: {e}")
            return self._get_fallback_dataset()
    
    def _get_fallback_dataset(self) -> Dict:
        """Minimal fallback dataset untuk TTS"""
        return {
            "pronouns": {
                "halus": {"saya": "abdi", "anda": "anjeun", "kamu": "anjeun"},
                "kasar": {"saya": "aing", "anda": "maneh", "kamu": "maneh"}
            },
            "verbs": {
                "halus": {"bantu": "bantosan", "bisa": "tiasa"},
                "kasar": {"bantu": "bantu", "bisa": "bisa"}
            },
            "greetings": {
                "halus": {
                    "hai": "wilujeng tepang",
                    "bisa bantu": "tiasa ngabantosan"
                },
                "kasar": {
                    "hai": "halo",
                    "bisa bantu": "bisa ngabantu"
                }
            }
        }
    
    def get_tone_specific_words(self, tone: str) -> Dict[str, str]:
        """Ambil kata-kata khas untuk tone tertentu dari dataset"""
        tone_words = {}
        
        categories = ['pronouns', 'verbs', 'adjectives', 'greetings', 'common_phrases', 'negations', 'confirmations']
        
        for category in categories:
            if category in self.dataset and tone in self.dataset[category]:
                tone_words.update(self.dataset[category][tone])
        
        return tone_words
    
    def get_mandatory_differences(self, tone: str) -> List[str]:
        """Ambil kata wajib yang membedakan halus dan kasar"""
        if 'mandatory_differences' in self.dataset:
            if tone == 'halus':
                return self.dataset['mandatory_differences'].get('halus_only', [])
            else:
                return self.dataset['mandatory_differences'].get('kasar_only', [])
        
        # Fallback
        if tone == 'halus':
            return ["abdi", "anjeun", "tiasa", "bantosan", "henteu", "parantos"]
        else:
            return ["aing", "maneh", "bisa", "teu", "geus"]

class TextPreprocessor:
    """Handles text preprocessing for TTS"""
    
    @staticmethod
    def prepare_text_for_tts(text: str) -> str:
        """
        Preprocessing text khusus untuk TTS agar simbol tidak disebutkan namanya,
        tapi tetap berfungsi sebagai penanda intonasi dan jeda.
        """
        try:
            tts_text = text
            
            # Sunda pronunciation map
            sunda_pronunciation_map = {
                # Pola vokal 'eu' khas Sunda
                "keun": "ke-un",
                "beak": "be-ak", 
                "rampes": "ram-pes",
                "eu": "euh",
                "leungeun": "leung-eun",
                "sapeuting": "sa-peu-ting",
                "heubeul": "heu-beul",
                "leuleus": "leu-leus",
                "teuing": "teu-ing",
                "heulang": "heu-lang",
                "meunang": "meu-nang",
                "meujeuhna": "meu-jeuh-na",
                
                # Pola -es / -is
                "manis": "ma-nis",
                "bages": "ba-ges", 
                "hadis": "ha-dis",
                
                # Diftong dan vokal ganda
                "soeang": "so-eang",
                "sae": "sa-e",
                "daek": "da-ek",
                "bae": "ba-e",
                "gae": "ga-e",
                "tea": "té-a",
                
                # Kata sapaan & ekspresi khas Sunda
                "punten": "punten",
                "mangga": "mangga",
                "someah": "so-meah",
                "parantos": "parantos",
                "piraku": "pi-raku",
                "nyaeta": "nya-eta",
                "kunaon": "ku-naon",
                "kumaha": "ku-ma-ha",
                "kumisan": "ku-mi-san",
                "sumuhun": "su-muhun",
                "sami": "sa-mi",
                "sami-sami": "sa-mi sa-mi",
                
                # Konsonan rangkap & nasal
                "pangngarana": "pang-ngarana",
                "ngaran": "ngaran",
                "ngaranna": "ngaranna",
                "nyarios": "nya-rios",
                "nyarita": "nya-rita",
                "nyuhunkeun": "nyu-hun-keun"
            }
            
            # Apply pronunciation fixes
            for original, replacement in sunda_pronunciation_map.items():
                tts_text = re.sub(
                    r"\b" + re.escape(original) + r"\b",
                    replacement,
                    tts_text,
                    flags=re.IGNORECASE
                )
            
            # Remove quotes but keep content
            quote_patterns = [
                (r'"([^"]*)"', r'\1'),
                (r"'([^']*)'", r'\1'),
                (r'"([^"]*)"', r'\1'),
                (r'`([^`]*)`', r'\1'),
            ]
            
            for pattern, replacement in quote_patterns:
                tts_text = re.sub(pattern, replacement, tts_text)
            
            # Handle brackets - convert to pauses
            bracket_patterns = [
                (r'\(([^)]*)\)', r', \1, '),
                (r'\[([^\]]*)\]', r', \1, '),
                (r'\{([^}]*)\}', r', \1, '),
            ]
            
            for pattern, replacement in bracket_patterns:
                tts_text = re.sub(pattern, replacement, tts_text)
            
            # Replace special symbols with natural pauses or words
            punctuation_replacements = {
                '—': ', ', '–': ', ', '―': ', ', '⸺': ', ',
                '…': ', ', '⋯': ', ',
                '/': ' atau ', '\\': ' ',
                ':': ', ', ';': ', ',
                '&': ' dan ',
                '@': ' at ',
                '#': '',
                '*': '',
                '+': ' plus ',
                '±': ' plus minus ',
                '=': ' sama dengan ',
                '%': ' persen',
                '$': ' dollar ',
                '€': ' euro ',
                '£': ' pound ',
                '¥': ' yen ',
                '₹': ' rupee ',
                '→': ' menuju ',
                '←': ' dari ',
                '↑': ' naik ',
                '↓': ' turun ',
                '×': ' kali ',
                '÷': ' bagi ',
                '²': ' kuadrat',
                '³': ' kubik',
                '°': ' derajat',
            }
            
            # Apply replacements
            for symbol, replacement in punctuation_replacements.items():
                tts_text = tts_text.replace(symbol, replacement)
            
            # Remove markdown formatting
            markdown_patterns = [
                (r'\*\*([^*]+)\*\*', r'\1'),
                (r'__([^_]+)__', r'\1'),
                (r'\*([^*]+)\*', r'\1'),
                (r'_([^_]+)_', r'\1'),
                (r'`([^`]+)`', r'\1'),
                (r'~~([^~]+)~~', r'\1'),
            ]
            
            for pattern, replacement in markdown_patterns:
                tts_text = re.sub(pattern, replacement, tts_text)
            
            # Clean up special characters
            special_chars = {
                '§': '', '¶': '', '†': '', '‡': '', '•': '',
                '‰': ' permil', '‱': ' permyriad',
                '№': ' nomor ', '℠': '', '™': '', '®': '', '©': '',
            }
            
            for char, replacement in special_chars.items():
                tts_text = tts_text.replace(char, replacement)
            
            # Whitespace cleanup
            tts_text = re.sub(r'\s+', ' ', tts_text)
            tts_text = re.sub(r'\s+([,.!?])', r'\1', tts_text)
            tts_text = re.sub(r',\s*,+', ',', tts_text)
            tts_text = re.sub(r'^,\s*', '', tts_text)
            tts_text = re.sub(r'\s*,$', '', tts_text)
            tts_text = tts_text.strip()
            
            # Ensure proper ending for intonation
            if tts_text and not tts_text[-1] in '.!?':
                tts_text += '.'
            
            logger.info(f"🎙️ TTS text prepared: '{text}' -> '{tts_text}'")
            return tts_text
            
        except Exception as e:
            logger.error(f"Error preparing text for TTS: {e}")
            return text

class SundaValidator:
    """Validates Sundanese tone consistency for TTS"""
    
    def __init__(self, dataset_manager: DatasetManager):
        self.dataset_manager = dataset_manager
    
    def validate_sunda_tone(self, text: str, expected_tone: str) -> bool:
        """Validasi apakah teks sesuai dengan tone yang diharapkan"""
        text_lower = text.lower()
        
        mandatory_words = self.dataset_manager.get_mandatory_differences(expected_tone)
        forbidden_tone = 'kasar' if expected_tone == 'halus' else 'halus'
        forbidden_words = self.dataset_manager.get_mandatory_differences(forbidden_tone)
        
        mandatory_found = [word for word in mandatory_words if word in text_lower]
        forbidden_found = [word for word in forbidden_words if word in text_lower]
        
        logger.info(f"🔍 Tone validation for {expected_tone}:")
        logger.info(f"   ✅ Mandatory found: {mandatory_found}")
        logger.info(f"   ❌ Forbidden found: {forbidden_found}")
        
        has_mandatory = len(mandatory_found) >= 1
        has_forbidden = len(forbidden_found) > 0
        
        is_valid = has_mandatory and not has_forbidden
        logger.info(f"   🎯 Valid: {is_valid}")
        
        return is_valid

class HonorificsFilter:
    """Handles honorifics detection and filtering"""
    
    @staticmethod
    def detect_honorifics_in_user_input(original_text: str) -> List[str]:
        """Deteksi sapaan/panggilan yang ada dalam input user"""
        honorifics = [
            'bapak', 'ibu', 'mama', 'papa', 'ayah', 'bapa',
            'teteh', 'akang', 'aa', 'teh', 'kang', 'eyang', 'aki', 'nini',
            'mamah', 'papah', 'abah', 'emak', 'bapa', 'ema',
            'pak', 'bu', 'mas', 'mbak', 'om', 'tante',
            'ustadz', 'ustadzah', 'kyai', 'habib'
        ]
        
        found_honorifics = []
        text_lower = original_text.lower()
        
        for honorific in honorifics:
            if honorific in text_lower:
                found_honorifics.append(honorific)
        
        return found_honorifics
    
    @staticmethod
    def filter_unwanted_honorifics(adapted_text: str, allowed_honorifics: List[str]) -> str:
        """Filter sapaan yang tidak relevan dari output Gemini"""
        unwanted_honorifics = [
            'bapak', 'ibu', 'mama', 'papa', 'teteh', 'akang', 'aa', 'teh', 'kang',
            'pak', 'bu', 'mas', 'mbak', 'om', 'tante', 'eyang', 'aki', 'nini'
        ]
        
        filtered_text = adapted_text
        for honorific in unwanted_honorifics:
            if honorific not in allowed_honorifics:
                patterns = [
                    rf'\b{honorific}\b[,\s]*',
                    rf'[,\s]*\b{honorific}\b',
                    rf'\b{honorific}\s+',
                ]
                for pattern in patterns:
                    filtered_text = re.sub(pattern, '', filtered_text, flags=re.IGNORECASE)
        
        # Clean up extra spaces and double commas
        filtered_text = re.sub(r'\s+', ' ', filtered_text)
        filtered_text = re.sub(r',\s*,', ',', filtered_text)
        filtered_text = filtered_text.strip()
        
        return filtered_text

class SundaPromptBuilder:
    """Builds prompts for Sunda text adaptation"""
    
    def __init__(self, dataset_manager: DatasetManager):
        self.dataset_manager = dataset_manager
    
    def create_enhanced_sunda_prompt(self, text: str, voice_type: str, politeness_level: str) -> str:
        """Create enhanced prompt dengan dataset JSON dan contoh yang kontras"""
        
        tone_words = self.dataset_manager.get_tone_specific_words(politeness_level)
        mandatory_words = self.dataset_manager.get_mandatory_differences(politeness_level)
        opposite_tone = 'kasar' if politeness_level == 'halus' else 'halus'
        forbidden_words = self.dataset_manager.get_mandatory_differences(opposite_tone)
        
        # Get examples
        examples = self._get_tone_contrast_examples(politeness_level)
        
        # Character-specific instructions
        profile = VOICE_PROFILES[voice_type]
        character_desc = f"{profile.name.upper()} - {profile.character} yang {profile.traits}"
        voice_style = f"suara yang mengalir seperti {profile.character.lower()} yang berbicara dengan hati"
        
        prompt = f"""TUGAS PENTING: Ubah ke bahasa Sunda {politeness_level.upper()} yang KONTRAS TOTAL dengan {opposite_tone} untuk {character_desc}!

ATURAN DATASET KETAT:
1. WAJIB gunakan minimal 2 kata dari: {', '.join(mandatory_words[:5])}
2. DILARANG TOTAL gunakan kata: {', '.join(forbidden_words[:5])}
3. Karakter: {character_desc}
4. Style suara: {voice_style}
5. 100% bahasa Sunda murni - NO campuran Indonesia!

{examples}

VALIDASI KETAT:
- Jika ada 1 kata {opposite_tone} saja = GAGAL TOTAL
- Harus ada minimal 2 kata khas {politeness_level.upper()}
- Harus terdengar {"SOPAN dan FORMAL" if politeness_level == "halus" else "SANTAI dan AKRAB"}

CONTOH PERBEDAAN MUTLAK UNTUK TTS:
Input: "Hai, bisa bantu saya?"
HALUS: "Wilujeng tepang! Aya naon anu tiasa abdi bantosan anjeun?"
KASAR: "Hai! Aya nu bisa dibantu aing?"

Input user: {text}

Jawaban MURNI {politeness_level.upper()} untuk {voice_type}:"""
        
        return prompt
    
    def _get_tone_contrast_examples(self, politeness_level: str) -> str:
        """Get contrasting examples for the tone"""
        if politeness_level == 'halus':
            return '''
CONTOH WAJIB HALUS (BERBEDA TOTAL dari kasar):
"Hai, bisa bantu?" → "Wilujeng tepang! Aya naon anu tiasa abdi bantosan anjeun?"
"Apa kabar?" → "Kumaha damang anjeun? Mudah-mudahan anjeun sehat pisan"
"Terima kasih" → "Hatur nuhun pisan, mudah-mudahan mangpaat kanggo anjeun"
"Saya tidak tahu" → "Abdi henteu terang, hapunten"
"Sudah selesai" → "Parantos réngsé, alhamdulillah"
"Bisa bantu saya?" → "Tiasa ngabantosan abdi?"
            '''
        else:
            return '''
CONTOH WAJIB KASAR (BERBEDA TOTAL dari halus):
"Hai, bisa bantu?" → "Hai, aya nu bisa dibantu?"
"Apa kabar?" → "Kumaha atuh maneh? Mudah-mudahan sehat"
"Terima kasih" → "Hatur nuhun, mudah-mudahan mangpaat"
"Saya tidak tahu" → "Aing teu nyaho"
"Sudah selesai" → "Geus réngsé"
"Bisa bantu saya?" → "Bisa ngabantu aing?"
            '''

class SundaTextAdapter:
    """Adapts text to Sundanese using AI and dataset"""
    
    def __init__(self):
        self.dataset_manager = DatasetManager()
        self.validator = SundaValidator(self.dataset_manager)
        self.honorifics_filter = HonorificsFilter()
        self.prompt_builder = SundaPromptBuilder(self.dataset_manager)
        self.gemini_manager = GeminiManager()
    
    def adapt_text_for_voice(self, text: str, voice_type: str, politeness_level: str = 'halus', user_id: Optional[str] = None) -> str:
        """Menggunakan Gemini AI dengan dataset JSON untuk adaptasi yang lebih akurat"""
        try:
            if not self.gemini_manager.is_available():
                logger.info("Gemini not available, using dataset fallback")
                return self._adapt_with_dataset_only(text, politeness_level)
            
            # Detect allowed honorifics from user input
            allowed_honorifics = self.honorifics_filter.detect_honorifics_in_user_input(text)
            logger.info(f"Allowed honorifics detected: {allowed_honorifics}")
            
            # Create enhanced prompt with dataset
            prompt = self.prompt_builder.create_enhanced_sunda_prompt(text, voice_type, politeness_level)
            
            try:
                logger.info(f"🤖 Generating Sunda adaptation for {voice_type} ({politeness_level})")
                
                try:
                    # Batasi waktu tunggu Gemini max 5 detik
                    adapted_text = asyncio.run(
                        asyncio.wait_for(
                            asyncio.to_thread(self.gemini_manager.generate_content, prompt),
                            timeout=5
                        )
                    )
                except asyncio.TimeoutError:
                    logger.warning("⚠️ Gemini terlalu lama (>5s), fallback ke dataset")
                    return self._adapt_with_dataset_only(text, politeness_level)
                
                # Clean up response
                adapted_text = adapted_text.replace('**', '').replace('*', '').strip()
                adapted_text = re.sub(r'^["\']|["\']$', '', adapted_text)
                
                # Get first line if multiple lines
                lines = adapted_text.split('\n')
                result = lines[0].strip() if lines else text
                
                # Filter unwanted honorifics
                result = self.honorifics_filter.filter_unwanted_honorifics(result, allowed_honorifics)
                
                # Validation with dataset
                if self.validator.validate_sunda_tone(result, politeness_level):
                    logger.info(f"✅ Valid {politeness_level} Sunda generated: {result}")
                    return result
                else:
                    logger.warning("⚠️ Validation failed, using dataset fallback")
                    return self._adapt_with_dataset_only(text, politeness_level)
                    
            except Exception as e:
                logger.error(f"Error in Gemini adaptation: {e}")
                return self._adapt_with_dataset_only(text, politeness_level)
        
        except Exception as e:
            logger.error(f"Error adapting text: {e}")
            return self._adapt_with_dataset_only(text, politeness_level)
    
    def _adapt_with_dataset_only(self, text: str, politeness_level: str) -> str:
        """Fallback adaptation menggunakan dataset JSON saja"""
        try:
            logger.info(f"Using dataset-only adaptation for {politeness_level}")
            
            result = text.lower()
            tone_words = self.dataset_manager.get_tone_specific_words(politeness_level)
            
            # Apply replacements
            for indo_word, sunda_word in tone_words.items():
                pattern = r'\b' + re.escape(indo_word.lower()) + r'\b'
                result = re.sub(pattern, sunda_word, result, flags=re.IGNORECASE)
            
            # Fallback responses based on common patterns
            fallback_responses = {
                'halus': {
                    'hai': 'Wilujeng tepang! Kumaha damang anjeun?',
                    'bisa bantu': 'Aya naon anu tiasa abdi bantosan?',
                    'terima kasih': 'Sami-sami, mudah-mudahan mangpaat kanggo anjeun',
                    'apa kabar': 'Kumaha damang anjeun? Mudah-mudahan sehat pisan'
                },
                'kasar': {
                    'hai': 'Hai! Kumaha atuh maneh?',
                    'bisa bantu': 'Aya nu bisa dibantu?',
                    'terima kasih': 'Sami-sami, mudah-mudahan mangpaat',
                    'apa kabar': 'Kumaha atuh maneh? Mudah-mudahan sehat'
                }
            }
            
            # Check for pattern matches
            for pattern, response in fallback_responses[politeness_level].items():
                if pattern in text.lower():
                    return response
            
            return result if result != text.lower() else text
            
        except Exception as e:
            logger.error(f"Dataset fallback error: {e}")
            return text

class AudioProcessor:
    """Handles audio processing and enhancement"""
    
    def __init__(self):
        self.text_preprocessor = TextPreprocessor()
    
    def generate_enhanced_gtts(self, text: str, voice_type: str, filename: str, politeness_level: str = 'halus') -> bool:
        """Enhanced gTTS dengan diferensiasi suara dan output OGG (Opus) konsisten"""
        try:
            logger.info(f"🎙️ Using enhanced gTTS for {voice_type} ({politeness_level})")

            # Prepare text for TTS
            tts_ready_text = self.text_preprocessor.prepare_text_for_tts(text)

            # Generate TTS
            temp_file = filename.replace('.ogg', TTSConfig.TEMP_FILE_SUFFIX)
            tts = gTTS(text=tts_ready_text, lang='id', slow=False, tld='co.id')
            tts.save(temp_file)

            # If pydub not available, basic conversion
            if not PYDUB_AVAILABLE:
                try:
                    audio = AudioSegment.from_file(temp_file)
                    audio.export(filename, format=TTSConfig.DEFAULT_AUDIO_FORMAT, 
                               codec=TTSConfig.DEFAULT_CODEC, 
                               parameters=["-ar", str(TTSConfig.DEFAULT_SAMPLE_RATE)])
                    self._cleanup_temp_file(temp_file)
                    logger.info(f"✅ Basic gTTS completed for {voice_type} as OGG")
                    return True
                except Exception as e:
                    os.rename(temp_file, filename)
                    logger.warning(f"⚠️ pydub unavailable, saved raw file: {e}")
                    return True

            # Enhanced processing with pydub
            return self._process_audio_with_enhancement(temp_file, filename, voice_type)

        except Exception as e:
            logger.error(f"❌ Enhanced gTTS error: {e}")
            return False
    
    def _process_audio_with_enhancement(self, temp_file: str, filename: str, voice_type: str) -> bool:
        """Process audio with voice-specific enhancements"""
        try:
            # Load temp MP3 file
            audio = AudioSegment.from_mp3(temp_file)
            
            # Get voice profile
            profile = VOICE_PROFILES[voice_type]
            
            # Apply pitch adjustment
            octaves = profile.pitch_adjustment
            new_sr = int(audio.frame_rate * (2.0 ** octaves))
            enhanced_audio = audio._spawn(
                audio.raw_data, 
                overrides={"frame_rate": new_sr}
            ).set_frame_rate(audio.frame_rate)

            # Apply filters
            filter_params = profile.filter_params
            enhanced_audio = enhanced_audio.low_pass_filter(filter_params['low_pass'])
            enhanced_audio = enhanced_audio.high_pass_filter(filter_params['high_pass'])
            enhanced_audio = enhanced_audio + filter_params['volume_boost']

            # Apply compression
            enhanced_audio = enhanced_audio.compress_dynamic_range(
                threshold=filter_params['compression_threshold'], 
                ratio=filter_params['compression_ratio']
            )

            # Apply speed adjustment
            enhanced_audio = enhanced_audio.speedup(playback_speed=profile.speed_multiplier)

            # Final normalization
            final_audio = enhanced_audio.normalize(headroom=1.0)
            final_audio = final_audio.set_frame_rate(TTSConfig.DEFAULT_SAMPLE_RATE)

            # Export as OGG Opus
            final_audio.export(
                filename, 
                format=TTSConfig.DEFAULT_AUDIO_FORMAT, 
                codec=TTSConfig.DEFAULT_CODEC, 
                parameters=["-ar", str(TTSConfig.DEFAULT_SAMPLE_RATE)]
            )
            
            self._cleanup_temp_file(temp_file)
            logger.info(f"✅ Enhanced gTTS completed for {voice_type} as OGG")
            return True
            
        except Exception as e:
            logger.error(f"❌ Audio enhancement error: {e}")
            # Fallback: basic conversion
            try:
                audio = AudioSegment.from_file(temp_file)
                audio.export(filename, format=TTSConfig.DEFAULT_AUDIO_FORMAT)
                self._cleanup_temp_file(temp_file)
                return True
            except Exception as fallback_e:
                logger.error(f"❌ Fallback conversion failed: {fallback_e}")
                return False
    
    def generate_natural_gtts_fallback(self, text: str, voice_type: str, filename: str) -> bool:
        """Fallback ke gTTS natural jika semua metode gagal"""
        try:
            logger.info(f"🎙️ Using fallback natural gTTS for {voice_type}")
            
            tts_ready_text = self.text_preprocessor.prepare_text_for_tts(text)
            
            tts = gTTS(text=tts_ready_text, lang='id', slow=True, tld='co.id')
            temp_file = filename + TTSConfig.TEMP_FILE_SUFFIX
            tts.save(temp_file)
            
            try:
                audio = AudioSegment.from_file(temp_file)
                audio.export(
                    filename, 
                    format=TTSConfig.DEFAULT_AUDIO_FORMAT, 
                    codec=TTSConfig.DEFAULT_CODEC, 
                    parameters=["-ar", str(TTSConfig.DEFAULT_SAMPLE_RATE)]
                )
                self._cleanup_temp_file(temp_file)
                logger.info(f"✅ Fallback gTTS completed for {voice_type} as OGG")
            except Exception as e:
                os.rename(temp_file, filename)
                logger.warning(f"⚠️ Failed to convert to OGG, saved as MP3: {e}")
            
            return True
            
        except Exception as e:
            logger.error(f"❌ Fallback gTTS error: {e}")
            return False
    
    @staticmethod
    def _cleanup_temp_file(temp_file: str):
        """Clean up temporary files safely"""
        try:
            if os.path.exists(temp_file):
                os.remove(temp_file)
        except Exception as e:
            logger.warning(f"Failed to cleanup temp file {temp_file}: {e}")

class VoiceInfoProvider:
    """Provides voice information and metadata"""
    
    @staticmethod
    def get_voice_info(voice_type: str, politeness_level: str) -> Dict[str, Union[str, int]]:
        """Get informasi lengkap tentang voice yang dipilih dengan integrasi dataset"""
        dataset_manager = DatasetManager()
        
        # Get voice profile
        profile = VOICE_PROFILES.get(voice_type, VOICE_PROFILES['neneng'])
        
        # Get politeness info from dataset
        politeness_examples = dataset_manager.get_mandatory_differences(politeness_level)
        
        politeness_info = {
            'halus': {
                'style': 'Sopan & Hormat',
                'examples': ', '.join(politeness_examples[:3])
            },
            'kasar': {
                'style': 'Santai & Akrab', 
                'examples': ', '.join(politeness_examples[:3])
            }
        }
        
        politeness = politeness_info[politeness_level]
        tone_words = dataset_manager.get_tone_specific_words(politeness_level)
        
        return {
            'name': f"{profile.emoji} {profile.name} ({politeness_level.title()})",
            'description': f"{profile.character} - {profile.traits} | {politeness['style']}",
            'examples': politeness['examples'],
            'dataset_words': len(tone_words)
        }
    
    @staticmethod
    def get_voice_emoji(voice_type: str) -> str:
        """Mendapatkan emoji untuk jenis suara"""
        return VOICE_PROFILES.get(voice_type, VOICE_PROFILES['neneng']).emoji
    
    @staticmethod
    def get_voice_name(voice_type: str) -> str:
        """Mendapatkan nama untuk jenis suara"""
        return VOICE_PROFILES.get(voice_type, VOICE_PROFILES['neneng']).name

class SundaneseTTSEngine:
    """Main TTS engine for Sundanese chatbot"""
    
    def __init__(self):
        self.text_adapter = SundaTextAdapter()
        self.audio_processor = AudioProcessor()
        self.voice_info_provider = VoiceInfoProvider()
    
    def generate_sundanese_tts(self, text: str, voice_type: str = 'neneng', politeness_level: str = 'halus', 
                             filename: Optional[str] = None, **kwargs) -> Optional[str]:
        """
        Generate TTS untuk bahasa Sunda dengan diferensiasi tone yang jelas
        
        Args:
            text: Teks yang akan dikonversi
            voice_type: 'neneng' (istri) atau 'nanang' (pameget)  
            politeness_level: 'halus' atau 'kasar'
            filename: Nama file output
            **kwargs: Additional parameters (user_id, etc.)
        
        Returns:
            Path file audio atau None jika gagal
        """
        try:
            if filename is None:
                filename = f"sunda_{voice_type}_{politeness_level}_{hash(text) % 10000}.ogg"
            
            logger.info(f"🎯 Starting Enhanced Sunda TTS: {voice_type} ({politeness_level})")
            
            # Adapt text to Sundanese with dataset
            adapted_text = self.text_adapter.adapt_text_for_voice(
                text, voice_type, politeness_level, kwargs.get('user_id')
            )
            logger.info(f"🔄 Adapted Sunda text ({politeness_level}): '{adapted_text}'")
            
            # Validate the adapted text
            if not self.text_adapter.validator.validate_sunda_tone(adapted_text, politeness_level):
                logger.warning(f"⚠️ Adapted text doesn't match {politeness_level} tone, using fallback")
                adapted_text = self.text_adapter._adapt_with_dataset_only(text, politeness_level)
            
            # Try TTS generation methods
            success = False
            
            # Method 1: Enhanced gTTS
            if self.audio_processor.generate_enhanced_gtts(adapted_text, voice_type, filename, politeness_level):
                success = True
            # Method 2: Fallback gTTS
            elif self.audio_processor.generate_natural_gtts_fallback(adapted_text, voice_type, filename):
                success = True
            
            if success and os.path.exists(filename) and os.path.getsize(filename) > 0:
                file_size = os.path.getsize(filename)
                voice_info = self.voice_info_provider.get_voice_info(voice_type, politeness_level)
                
                logger.info(f"✅ TTS Success!")
                logger.info(f"🎭 {voice_info['name']}")
                logger.info(f"📁 File: {filename} ({file_size:,} bytes)")
                
                return filename
            
            logger.error("❌ All TTS methods failed")
            return None
            
        except Exception as e:
            logger.error(f"❌ Error in Sunda TTS generation: {e}")
            return None

# Initialize TTS engine
tts_engine = SundaneseTTSEngine()

# Backward compatibility functions
def generate_sundanese_tts(text: str, voice_type: str = 'neneng', politeness_level: str = 'halus', 
                         filename: Optional[str] = None, **kwargs) -> Optional[str]:
    """Backward compatibility wrapper"""
    return tts_engine.generate_sundanese_tts(text, voice_type, politeness_level, filename, **kwargs)

def adapt_text_for_voice(text: str, voice_type: str, politeness_level: str = 'halus', user_id: Optional[str] = None) -> str:
    """Backward compatibility wrapper"""
    return tts_engine.text_adapter.adapt_text_for_voice(text, voice_type, politeness_level, user_id)

def prepare_text_for_tts_only(text: str) -> str:
    """Backward compatibility wrapper"""
    return TextPreprocessor.prepare_text_for_tts(text)

def get_voice_info(voice_type: str, politeness_level: str) -> Dict[str, Union[str, int]]:
    """Backward compatibility wrapper"""
    return VoiceInfoProvider.get_voice_info(voice_type, politeness_level)

def get_voice_emoji(voice_type: str) -> str:
    """Backward compatibility wrapper"""
    return VoiceInfoProvider.get_voice_emoji(voice_type)

def get_voice_name(voice_type: str) -> str:
    """Backward compatibility wrapper"""
    return VoiceInfoProvider.get_voice_name(voice_type)

# Test functions (should be moved to separate test file)
def test_tone_differences_tts():
    """Test untuk memastikan perbedaan tone yang jelas dengan dataset JSON"""
    test_inputs = [
        "Hai, bisa bantu saya?",
        "Apa kabar?", 
        "Terima kasih banyak",
        "Saya tidak tahu",
        "Sudah selesai"
    ]
    
    print("=" * 80)
    print("🧪 TEST DIFERENSIASI BAHASA SUNDA HALUS vs KASAR dengan Dataset JSON")
    print("=" * 80)
    
    for input_text in test_inputs:
        print(f"\n🎯 INPUT: {input_text}")
        print("-" * 50)
        
        # Test adaptasi untuk kedua tone
        adapted_halus = tts_engine.text_adapter.adapt_text_for_voice(input_text, 'neneng', 'halus')
        adapted_kasar = tts_engine.text_adapter.adapt_text_for_voice(input_text, 'nanang', 'kasar')
        
        print(f"🔄 HALUS (Neneng):  {adapted_halus}")
        print(f"🔄 KASAR (Nanang):  {adapted_kasar}")
        
        # Validasi dengan dataset
        halus_valid = tts_engine.text_adapter.validator.validate_sunda_tone(adapted_halus, 'halus')
        kasar_valid = tts_engine.text_adapter.validator.validate_sunda_tone(adapted_kasar, 'kasar')
        
        print(f"✅ Validasi Halus: {halus_valid}")
        print(f"✅ Validasi Kasar: {kasar_valid}")
        
        # Check differences
        if adapted_halus.lower() != adapted_kasar.lower():
            print("🎉 BERBEDA - Perfect!")
            
            # Show specific differences from dataset
            halus_words = tts_engine.text_adapter.dataset_manager.get_mandatory_differences('halus')
            kasar_words = tts_engine.text_adapter.dataset_manager.get_mandatory_differences('kasar')
            
            halus_found = [word for word in halus_words if word in adapted_halus.lower()]
            kasar_found = [word for word in kasar_words if word in adapted_kasar.lower()]
            
            if halus_found:
                print(f"  🎭 Kata halus: {', '.join(halus_found)}")
            if kasar_found:
                print(f"  🎭 Kata kasar: {', '.join(kasar_found)}")
        else:
            print("❌ SAMA - Perlu perbaikan!")

def test_sunda_voices_with_dataset():
    """Test semua kombinasi voice dan tingkat kesopanan dengan dataset JSON"""
    test_cases = [
        ('neneng', 'halus', "Hai, bisa bantu saya?"),
        ('neneng', 'kasar', "Hai, bisa bantu saya?"),
        ('nanang', 'halus', "Terima kasih banyak, sangat membantu."),
        ('nanang', 'kasar', "Terima kasih banyak, sangat membantu.")
    ]
    
    logger.info("🧪 Testing Sunda TTS with Dataset JSON Integration...")
    
    for voice_type, politeness_level, text in test_cases:
        info = get_voice_info(voice_type, politeness_level)
        filename = f"test_{voice_type}_{politeness_level}_dataset.ogg"
        
        print(f"\n🎯 Testing: {info['name']}")
        print(f"🔍 Style: {info['description']}")
        print(f"💬 Dataset words: {info['dataset_words']}")
        print(f"📤 Examples: {info['examples']}")
        
        # Test text adaptation
        adapted = tts_engine.text_adapter.adapt_text_for_voice(text, voice_type, politeness_level)
        print(f"🔄 Adapted: {adapted}")
        
        # Test validation
        valid = tts_engine.text_adapter.validator.validate_sunda_tone(adapted, politeness_level)
        print(f"✅ Valid: {valid}")
        
        # Generate TTS
        result = generate_sundanese_tts(text, voice_type, politeness_level, filename)
        
        if result:
            print(f"🎵 TTS Success: {result}")
        else:
            print(f"❌ TTS Failed")
    
    return True

def debug_dataset_integration():
    """Debug function untuk mengecek integrasi dataset"""
    print("=" * 60)
    print("🔍 DEBUG DATASET INTEGRATION")
    print("=" * 60)
    
    dataset_manager = DatasetManager()
    
    # Check dataset loading
    print(f"📊 Dataset loaded: {len(dataset_manager.dataset)} categories")
    
    for category in ['pronouns', 'verbs', 'greetings', 'common_phrases']:
        if category in dataset_manager.dataset:
            halus_count = len(dataset_manager.dataset[category].get('halus', {}))
            kasar_count = len(dataset_manager.dataset[category].get('kasar', {}))
            print(f"  {category}: Halus({halus_count}), Kasar({kasar_count})")
    
    # Test word retrieval
    print(f"\n🎭 Mandatory differences:")
    halus_mandatory = dataset_manager.get_mandatory_differences('halus')
    kasar_mandatory = dataset_manager.get_mandatory_differences('kasar')
    print(f"  Halus only: {halus_mandatory}")
    print(f"  Kasar only: {kasar_mandatory}")
    
    # Test tone-specific words
    print(f"\n🔍 Tone-specific words:")
    halus_words = dataset_manager.get_tone_specific_words('halus')
    kasar_words = dataset_manager.get_tone_specific_words('kasar')
    print(f"  Halus words: {len(halus_words)} total")
    print(f"  Kasar words: {len(kasar_words)} total")
    
    # Test validation
    test_sentences = [
        ("Wilujeng tepang! Aya naon anu tiasa abdi bantosan anjeun?", "halus"),
        ("Hai! Aya nu bisa dibantu aing?", "kasar"),
        ("Abdi henteu terang, hapunten", "halus"), 
        ("Aing teu nyaho", "kasar")
    ]
    
    validator = SundaValidator(dataset_manager)
    print(f"\n🧪 Validation tests:")
    for sentence, expected_tone in test_sentences:
        is_valid = validator.validate_sunda_tone(sentence, expected_tone)
        print(f"  '{sentence}' -> {expected_tone}: {is_valid}")

if __name__ == "__main__":
    # Test enhanced TTS with dataset integration
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    print("🚀 Starting Enhanced Sunda TTS Tests with Dataset JSON Integration")
    
    # Debug dataset integration
    debug_dataset_integration()
    # Test tone differences
    test_tone_differences_tts()
    # Test voices
    test_sunda_voices_with_dataset()