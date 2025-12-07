import re
import logging
from typing import Dict, List, Optional, Tuple, Set
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)

class IntentType(Enum):
    """Intent types for better classification"""
    CHAT = "chat"
    SWITCH_VOICE_NENENG = "switch_to_neneng"
    SWITCH_VOICE_NANANG = "switch_to_nanang"
    SWITCH_TONE_HALUS = "switch_to_halus"
    SWITCH_TONE_KASAR = "switch_to_kasar"
    SHOW_VOICE_OPTIONS = "show_voice_options"
    SHOW_TONE_OPTIONS = "show_tone_options"
    HELP = "help"
    GREETING = "greeting"
    THANKS = "thanks"

@dataclass
class UserAnalysis:
    """Comprehensive user input analysis"""
    intent: IntentType
    confidence: float
    detected_addresses: List[str]
    is_casual: bool
    suggested_tone: Optional[str]
    context_note: str
    original_language: str  # 'indonesian', 'sundanese', 'mixed'
    urgency_level: str  # 'low', 'medium', 'high'

class SundaneseLanguageDetector:
    """Enhanced Sundanese language detection"""
    
    def __init__(self):
        # Core Sundanese words with confidence weights
        self.sundanese_indicators = {
            # High confidence indicators (0.9-1.0)
            'sampurasun': 1.0, 'rampes': 1.0, 'wilujeng': 0.95,
            'kumaha': 0.9, 'naon': 0.9, 'dimana': 0.85, 'iraha': 0.9,
            
            # Medium confidence (0.6-0.8)
            'abdi': 0.8, 'anjeun': 0.8, 'tiasa': 0.75, 'henteu': 0.7,
            'parantos': 0.7, 'nuhun': 0.65, 'punten': 0.6, 'hapunten': 0.6,
            
            # Common Sundanese particles (0.4-0.6)
            'téh': 0.5, 'mah': 0.4, 'euy': 0.6, 'weh': 0.5, 'atuh': 0.5,
            'atos': 0.4, 'keneh': 0.4, 'saha': 0.5,
            
            # Informal Sundanese (0.6-0.8)
            'aing': 0.8, 'maneh': 0.8, 'teu': 0.7, 'geus': 0.6,
            'nyaho': 0.6, 'bisa': 0.4  # 'bisa' less confident as it's also Indonesian
        }
        
        # Indonesian indicators for mixed detection
        self.indonesian_indicators = {
            'saya': 0.8, 'anda': 0.8, 'bisa': 0.6, 'tidak': 0.9,
            'sudah': 0.8, 'belum': 0.8, 'akan': 0.8, 'sedang': 0.8
        }
    
    def detect_language_composition(self, text: str) -> Dict[str, float]:
        """Detect language composition with confidence scores"""
        text_words = text.lower().split()
        total_words = len(text_words)
        
        if total_words == 0:
            return {'indonesian': 1.0, 'sundanese': 0.0, 'mixed': 0.0}
        
        sundanese_score = 0.0
        indonesian_score = 0.0
        
        for word in text_words:
            # Check Sundanese indicators
            for sunda_word, confidence in self.sundanese_indicators.items():
                if sunda_word in word or word in sunda_word:
                    sundanese_score += confidence
                    break
            
            # Check Indonesian indicators
            for indo_word, confidence in self.indonesian_indicators.items():
                if word == indo_word:
                    indonesian_score += confidence
                    break
        
        # Normalize scores
        sundanese_ratio = sundanese_score / total_words
        indonesian_ratio = indonesian_score / total_words
        
        # Determine dominant language
        if sundanese_ratio > 0.3:
            if indonesian_ratio > 0.2:
                return {'sundanese': sundanese_ratio, 'indonesian': indonesian_ratio, 'mixed': 0.8}
            else:
                return {'sundanese': min(1.0, sundanese_ratio + 0.2), 'indonesian': indonesian_ratio, 'mixed': 0.0}
        elif indonesian_ratio > 0.4:
            return {'sundanese': sundanese_ratio, 'indonesian': min(1.0, indonesian_ratio + 0.1), 'mixed': 0.0}
        else:
            # Default to Indonesian for ambiguous cases
            return {'sundanese': sundanese_ratio, 'indonesian': 0.6, 'mixed': 0.0}

class SmartIntentClassifier:
    """Intelligent intent classification for Telegram chat"""
    
    def __init__(self):
        # SIMPLIFIED: Only specific and essential command patterns
        self.voice_commands = {
            IntentType.SWITCH_VOICE_NENENG: {
                'patterns': [
                    r'\bganti\s+suara\s+neneng\b',  # "ganti suara neneng"
                ],
                'exact_matches': ['neneng']  # standalone "neneng"
            },
            IntentType.SWITCH_VOICE_NANANG: {
                'patterns': [
                    r'\bganti\s+suara\s+nanang\b',  # "ganti suara nanang"
                ],
                'exact_matches': ['nanang']  # standalone "nanang"
            },
            IntentType.SWITCH_TONE_HALUS: {
                'patterns': [
                    r'\bganti\s+ke\s+halus\b',  # "ganti ke halus"
                ],
                'exact_matches': ['halus']  # standalone "halus"
            },
            IntentType.SWITCH_TONE_KASAR: {
                'patterns': [
                    r'\bganti\s+ke\s+kasar\b',  # "ganti ke kasar"
                ],
                'exact_matches': ['kasar']  # standalone "kasar"
            }
        }
        
        # ADDED: Blacklist patterns to prevent false positives
        self.blacklist_patterns = {
            # Words that shouldn't trigger switching when used in context
            IntentType.SWITCH_TONE_HALUS: [
                r'\bsangat\s+halus\b',      # "sangat halus"
                r'\bkulit\s+halus\b',       # "kulit halus"
                r'\btexture\s+halus\b',     # "texture halus"
                r'\bhalus\s+(banget|sekali)\b', # "halus banget"
                r'\blebih\s+halus\b',       # "lebih halus"
                r'\bhalus\s+(nya|nya)\b',   # "halusnya"
                r'\byang\s+halus\b',        # "yang halus"
                r'\bterasa\s+halus\b',      # "terasa halus"
                r'\btidak\s+halus\b',       # "tidak halus"
            ],
            IntentType.SWITCH_TONE_KASAR: [
                r'\bsangat\s+kasar\b',      # "sangat kasar"
                r'\bsuara\s+kasar\b',       # "suara kasar" (voice quality, not tone setting)
                r'\bkasar\s+(banget|sekali)\b', # "kasar banget"
                r'\blebih\s+kasar\b',       # "lebih kasar"
                r'\bkasar\s+(nya|nya)\b',   # "kasarnya"
                r'\byang\s+kasar\b',        # "yang kasar"
                r'\bterasa\s+kasar\b',      # "terasa kasar"
                r'\btidak\s+kasar\b',       # "tidak kasar"
            ],
            IntentType.SWITCH_VOICE_NENENG: [
                r'\bneneng\s+(saya|ku|aku)\b',   # "neneng saya/ku/aku"
                r'\bsi\s+neneng\b',              # "si neneng"
                r'\bneneng\s+(cantik|baik)\b',   # "neneng cantik/baik"
                r'\bdengan\s+neneng\b',          # "dengan neneng"
                r'\bmama\s+neneng\b',            # "mama neneng"
            ],
            IntentType.SWITCH_VOICE_NANANG: [
                r'\bnanang\s+(saya|ku|aku)\b',   # "nanang saya/ku/aku"
                r'\bsi\s+nanang\b',              # "si nanang"
                r'\bnanang\s+(ganteng|baik)\b',  # "nanang ganteng/baik"
                r'\bdengan\s+nanang\b',          # "dengan nanang"
                r'\bpapa\s+nanang\b',            # "papa nanang"
            ]
        }
        
        self.general_patterns = {
            IntentType.SHOW_VOICE_OPTIONS: [
                r'\b(pilihan|opsi|daftar)\s+(suara|voice)\b',
                r'\b(suara|voice)\s+(apa|mana)\s+(saja|aja)\b',
                r'\bganti\s+suara\b(?!\s+(neneng|nanang))'
            ],
            IntentType.SHOW_TONE_OPTIONS: [
                r'\b(pilihan|opsi|daftar)\s+(bahasa|tone)\b',
                r'\b(bahasa|tone)\s+(apa|mana)\s+(saja|aja)\b',
                r'\bganti\s+bahasa\b(?!\s+(halus|kasar))'
            ],
            IntentType.HELP: [
                r'\b(help|bantuan|gimana|bagaimana)\b',
                r'\bapa\s+(yang\s+)?(bisa|bisa\s+di)\b',
                r'\bcaranya\s+(gimana|bagaimana)\b'
            ],
            IntentType.GREETING: [
                r'\b(hai|halo|hi|hello|selamat)\b',
                r'\b(sampurasun|wilujeng)\b',
                r'\bassalamualaikum\b'
            ],
            IntentType.THANKS: [
                r'\b(terima\s+kasih|makasih|thanks|nuhun)\b',
                r'\bthank\s+you\b'
            ]
        }
    
    def _has_blacklist_match(self, text: str, intent_type: IntentType) -> bool:
        """Check if text matches blacklist patterns for the intent type"""
        if intent_type not in self.blacklist_patterns:
            return False
        
        text_lower = text.lower()
        for pattern in self.blacklist_patterns[intent_type]:
            if re.search(pattern, text_lower):
                logger.debug(f"Blacklist match found for {intent_type}: {pattern}")
                return True
        return False
    
    def classify_intent(self, text: str) -> Tuple[IntentType, float]:
        """Classify user intent with confidence score"""
        text_clean = text.lower().strip()
        
        # FIXED: Check blacklist first for voice/tone commands
        for intent_type in [IntentType.SWITCH_TONE_HALUS, IntentType.SWITCH_TONE_KASAR, 
                           IntentType.SWITCH_VOICE_NENENG, IntentType.SWITCH_VOICE_NANANG]:
            if self._has_blacklist_match(text_clean, intent_type):
                logger.debug(f"Intent {intent_type} blocked by blacklist for text: {text_clean}")
                continue
        
        # Check exact matches first (highest confidence)
        for intent_type, config in self.voice_commands.items():
            # Skip if blacklisted
            if self._has_blacklist_match(text_clean, intent_type):
                continue
                
            for exact_match in config['exact_matches']:
                if text_clean == exact_match:
                    return intent_type, 1.0
        
        # Check voice command patterns
        for intent_type, config in self.voice_commands.items():
            # Skip if blacklisted
            if self._has_blacklist_match(text_clean, intent_type):
                continue
                
            for pattern in config['patterns']:
                if re.search(pattern, text_clean):
                    # ADDED: Additional context check for higher confidence
                    if self._has_switching_context(text_clean):
                        return intent_type, 0.9
                    else:
                        # Lower confidence if no clear switching context
                        logger.debug(f"Pattern matched but no switching context: {text_clean}")
                        continue
        
        # Check general patterns
        for intent_type, patterns in self.general_patterns.items():
            for pattern in patterns:
                if re.search(pattern, text_clean):
                    confidence = 0.8 if intent_type in [IntentType.HELP, IntentType.GREETING, IntentType.THANKS] else 0.7
                    return intent_type, confidence
        
        # Default to chat
        return IntentType.CHAT, 0.5
    
    def _has_switching_context(self, text: str) -> bool:
        """Check if text has explicit switching context"""
        switching_indicators = [
            'ganti', 'ubah', 'pakai', 'pake', 'switch', 'pilih', 
            'ke ', 'suara ', 'bahasa ', 'tone ', 'mode '
        ]
        return any(indicator in text for indicator in switching_indicators)

class ContextualAddressDetector:
    """Enhanced address/honorific detection with context"""
    
    def __init__(self):
        self.address_patterns = {
            # Family terms
            'family': {
                'formal': ['bapak', 'ibu', 'mama', 'papa', 'ayah', 'bapa'],
                'sundanese': ['teteh', 'akang', 'aa', 'teh', 'kang', 'eyang', 'aki', 'nini'],
                'casual': ['mas', 'mbak', 'bang', 'abang', 'kakak', 'kak', 'adik', 'dik'],
                'elder': ['om', 'tante', 'paman', 'bibi']
            },
            # Professional terms
            'professional': ['dokter', 'dok', 'guru', 'ustadz', 'ustadzah', 'kyai', 'habib'],
            # Regional variations
            'regional': ['mamah', 'papah', 'abah', 'emak', 'ema']
        }
    
    def detect_addresses_with_context(self, text: str) -> Dict[str, any]:
        """Detect addresses with contextual information"""
        text_lower = text.lower()
        found_addresses = []
        context_info = {
            'formality_level': 'neutral',
            'cultural_context': 'general',
            'suggested_tone': 'auto',
            'relationship_type': 'unknown'
        }
        
        # Check each category
        for category, subcategories in self.address_patterns.items():
            if category == 'family':
                for subcat, terms in subcategories.items():
                    for term in terms:
                        if re.search(r'\b' + re.escape(term) + r'\b', text_lower):
                            found_addresses.append(term)
                            
                            # Set context based on subcategory
                            if subcat == 'formal':
                                context_info['formality_level'] = 'high'
                                context_info['suggested_tone'] = 'halus'
                                context_info['relationship_type'] = 'formal_family'
                            elif subcat == 'sundanese':
                                context_info['cultural_context'] = 'sundanese'
                                context_info['formality_level'] = 'medium'
                                context_info['relationship_type'] = 'sundanese_family'
                            elif subcat == 'casual':
                                context_info['formality_level'] = 'low'
                                context_info['suggested_tone'] = 'kasar'
                                context_info['relationship_type'] = 'casual_family'
            else:
                # Handle professional and regional
                terms = subcategories if isinstance(subcategories, list) else []
                for term in terms:
                    if re.search(r'\b' + re.escape(term) + r'\b', text_lower):
                        found_addresses.append(term)
                        if category == 'professional':
                            context_info['formality_level'] = 'high'
                            context_info['suggested_tone'] = 'halus'
                            context_info['relationship_type'] = 'professional'
        
        return {
            'addresses': list(set(found_addresses)),
            'context': context_info,
            'has_address': len(found_addresses) > 0
        }

class ConversationAnalyzer:
    """Main analyzer combining all NLP components"""
    
    def __init__(self):
        self.language_detector = SundaneseLanguageDetector()
        self.intent_classifier = SmartIntentClassifier()
        self.address_detector = ContextualAddressDetector()
    
    def analyze_comprehensive(self, text: str, conversation_history: List[str] = None) -> UserAnalysis:
        """Comprehensive analysis of user input"""
        
        # Language detection
        lang_composition = self.language_detector.detect_language_composition(text)
        dominant_lang = max(lang_composition.items(), key=lambda x: x[1])[0]
        
        # Intent classification
        intent, intent_confidence = self.intent_classifier.classify_intent(text)
        
        # Address detection with context
        address_info = self.address_detector.detect_addresses_with_context(text)
        
        # Determine casualness
        casual_indicators = ['hai', 'halo', 'gimana', 'udah', 'belum', 'kok', 'sih']
        is_casual = any(indicator in text.lower() for indicator in casual_indicators) or len(text.split()) <= 3
        
        # Determine urgency based on punctuation and words
        urgency_indicators = ['urgent', 'cepat', 'sekarang', 'penting', '!', '!!!']
        urgency_level = 'high' if any(indicator in text.lower() for indicator in urgency_indicators) else 'low'
        
        # Determine suggested tone
        suggested_tone = address_info['context']['suggested_tone']
        if suggested_tone == 'auto':
            if intent in [IntentType.SWITCH_TONE_HALUS]:
                suggested_tone = 'halus'
            elif intent in [IntentType.SWITCH_TONE_KASAR]:
                suggested_tone = 'kasar'
            else:
                suggested_tone = 'halus' if address_info['context']['formality_level'] == 'high' else 'auto'
        
        # Generate context note
        context_parts = []
        if address_info['has_address']:
            context_parts.append(f"Menggunakan sapaan: {', '.join(address_info['addresses'])}")
        
        if address_info['context']['cultural_context'] == 'sundanese':
            context_parts.append("Konteks budaya Sunda")
        
        if address_info['context']['relationship_type'] != 'unknown':
            context_parts.append(f"Hubungan: {address_info['context']['relationship_type']}")
        
        context_note = '. '.join(context_parts) if context_parts else "Percakapan umum"
        
        return UserAnalysis(
            intent=intent,
            confidence=intent_confidence,
            detected_addresses=address_info['addresses'],
            is_casual=is_casual,
            suggested_tone=suggested_tone,
            context_note=context_note,
            original_language=dominant_lang,
            urgency_level=urgency_level
        )

# Simplified public API functions for backward compatibility
def detect_intent_and_mode(text: str) -> Tuple[str, Optional[str]]:
    """Simplified intent detection for backward compatibility"""
    analyzer = ConversationAnalyzer()
    analysis = analyzer.analyze_comprehensive(text)
    
    # Map new intents to old format
    intent_mapping = {
        IntentType.CHAT: 'translate',
        IntentType.SWITCH_VOICE_NENENG: 'switch_to_neneng',
        IntentType.SWITCH_VOICE_NANANG: 'switch_to_nanang',
        IntentType.SWITCH_TONE_HALUS: 'switch_to_halus',
        IntentType.SWITCH_TONE_KASAR: 'switch_to_kasar',
        IntentType.SHOW_VOICE_OPTIONS: 'show_voice_options',
        IntentType.SHOW_TONE_OPTIONS: 'show_language_options',
        IntentType.HELP: 'help',
        IntentType.GREETING: 'translate',
        IntentType.THANKS: 'translate'
    }
    
    return intent_mapping.get(analysis.intent, 'translate'), None

def analyze_user_input_comprehensive(text: str) -> Dict:
    """Enhanced comprehensive analysis"""
    analyzer = ConversationAnalyzer()
    analysis = analyzer.analyze_comprehensive(text)
    
    return {
        'intent': analysis.intent.value,
        'confidence': analysis.confidence,
        'detected_addresses': analysis.detected_addresses,
        'is_casual': analysis.is_casual,
        'suggested_tone': analysis.suggested_tone,
        'context_note': analysis.context_note,
        'original_language': analysis.original_language,
        'urgency_level': analysis.urgency_level,
        'should_avoid_addressing': len(analysis.detected_addresses) == 0
    }

def is_greeting_or_casual(text: str) -> bool:
    """Enhanced casual detection"""
    analyzer = ConversationAnalyzer()
    analysis = analyzer.analyze_comprehensive(text)
    return analysis.is_casual or analysis.intent in [IntentType.GREETING, IntentType.THANKS]

# Legacy functions maintained for compatibility
def detect_voice_preference(text: str) -> Optional[str]:
    """Disabled - returns None to prevent unwanted switching"""
    return None

def detect_user_addressing(text: str) -> List[str]:
    """Enhanced address detection"""
    analyzer = ConversationAnalyzer()
    analysis = analyzer.analyze_comprehensive(text)
    return analysis.detected_addresses

def get_appropriate_addressing_context(user_input: str, detected_addresses: List[str]) -> Dict:
    """Enhanced addressing context"""
    analyzer = ConversationAnalyzer()
    analysis = analyzer.analyze_comprehensive(user_input)
    
    if not analysis.detected_addresses:
        return {
            'allowed_addresses': [],
            'context_note': "Hindari penggunaan sapaan karena user tidak menggunakannya",
            'should_avoid_addressing': True,
            'suggested_tone': 'auto',
            'suggested_voice': None
        }
    
    return {
        'allowed_addresses': analysis.detected_addresses,
        'context_note': analysis.context_note,
        'should_avoid_addressing': False,
        'suggested_tone': analysis.suggested_tone,
        'suggested_voice': None
    }

def create_context_aware_prompt_addition(analysis_result: Dict) -> str:
    """Create context-aware prompt additions"""
    if analysis_result.get('should_avoid_addressing', False):
        return "\nPENTING: JANGAN gunakan kata sapaan karena user tidak menggunakannya."
    
    addresses = analysis_result.get('detected_addresses', [])
    context = analysis_result.get('context_note', '')
    
    if addresses:
        return f"\nKONTEKS: {context}\nSapaan yang BOLEH: {', '.join(addresses)}"
    
    return f"\nKONTEKS: {context}"