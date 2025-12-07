import os
import io
import tempfile
import logging
import asyncio
import time
from typing import Optional, Dict, List, Tuple, Union
from dataclasses import dataclass
from pathlib import Path

import speech_recognition as sr
import requests
from config import PYDUB_AVAILABLE

if PYDUB_AVAILABLE:
    from pydub import AudioSegment
    from pydub.silence import split_on_silence
    from pydub.effects import normalize, high_pass_filter

logger = logging.getLogger(__name__)

@dataclass
class STTResult:
    """STT Result with metadata"""
    text: str
    confidence: float
    language_detected: str
    processing_time: float
    audio_duration: float
    quality_score: float
    error_message: Optional[str] = None

class TelegramAudioProcessor:
    """Handles Telegram-specific audio processing"""
    
    def __init__(self):
        self.supported_formats = ['.ogg', '.mp3', '.wav', '.m4a', '.opus']
        self.target_sample_rate = 16000  # Optimal for speech recognition
        self.target_channels = 1  # Mono for better STT performance
    
    def validate_audio_file(self, file_path: str) -> Dict[str, any]:
        """Validate audio file for processing"""
        validation_result = {
            'valid': False,
            'file_size': 0,
            'format': None,
            'duration': 0,
            'sample_rate': 0,
            'channels': 0,
            'error': None
        }
        
        try:
            if not os.path.exists(file_path):
                validation_result['error'] = "File teu kapendak"
                return validation_result
            
            file_size = os.path.getsize(file_path)
            if file_size == 0:
                validation_result['error'] = "File audio kosong"
                return validation_result
            
            validation_result['file_size'] = file_size
            
            # Check file extension
            file_ext = Path(file_path).suffix.lower()
            if file_ext not in self.supported_formats:
                validation_result['error'] = f"Format {file_ext} teu didukung"
                return validation_result
            
            validation_result['format'] = file_ext
            
            # If pydub available, get detailed info
            if PYDUB_AVAILABLE:
                try:
                    audio = AudioSegment.from_file(file_path)
                    validation_result['duration'] = len(audio) / 1000.0  # Convert to seconds
                    validation_result['sample_rate'] = audio.frame_rate
                    validation_result['channels'] = audio.channels
                    
                    # Check if audio is too short or too long
                    if validation_result['duration'] < 0.5:
                        validation_result['error'] = "Audio pondok teuing (< 0.5 detik)"
                        return validation_result
                    elif validation_result['duration'] > 300:  # 5 minutes max
                        validation_result['error'] = "Audio panjang teuing (> 5 menit)"
                        return validation_result
                    
                    validation_result['valid'] = True
                    
                except Exception as e:
                    validation_result['error'] = f"Error maca audio: {str(e)}"
                    return validation_result
            else:
                # Basic validation without pydub
                if file_size > 50 * 1024 * 1024:  # 50MB max
                    validation_result['error'] = "File ageung teuing"
                    return validation_result
                
                validation_result['valid'] = True
            
            return validation_result
            
        except Exception as e:
            validation_result['error'] = f"Error validasi: {str(e)}"
            return validation_result
    
    def preprocess_audio(self, file_path: str) -> Optional[str]:
        """Preprocess audio for better STT results"""
        try:
            if not PYDUB_AVAILABLE:
                logger.warning("Pydub teu aya, skip preprocessing")
                return file_path
            
            logger.info(f"🔧 Preprocessing audio: {file_path}")
            
            # Load audio
            audio = AudioSegment.from_file(file_path)
            
            # Normalize audio levels
            normalized_audio = normalize(audio)
            
            # Convert to optimal format for STT
            processed_audio = normalized_audio.set_frame_rate(self.target_sample_rate)
            processed_audio = processed_audio.set_channels(self.target_channels)
            
            # Apply high-pass filter to reduce background noise
            processed_audio = high_pass_filter(processed_audio, cutoff=80)
            
            # Trim silence from start and end
            processed_audio = processed_audio.strip_silence(silence_thresh=-40, silence_len=300)
            
            # If audio is very quiet, boost volume
            if processed_audio.max_dBFS < -30:
                processed_audio = processed_audio + (-20 - processed_audio.max_dBFS)
            
            # Save preprocessed audio
            processed_path = file_path.replace(Path(file_path).suffix, '_processed.wav')
            processed_audio.export(processed_path, format='wav')
            
            logger.info(f"✅ Audio preprocessing réngsé: {processed_path}")
            return processed_path
            
        except Exception as e:
            logger.error(f"❌ Audio preprocessing gagal: {e}")
            return file_path  # Return original file if preprocessing fails

class SundaneseIndonesianSTTEngine:
    """STT engine specialized for Sundanese and Indonesian only"""
    
    def __init__(self):
        self.recognizer = sr.Recognizer()
        self.audio_processor = TelegramAudioProcessor()
        
        # Configure recognizer for better Indonesian/Sundanese recognition
        self.recognizer.energy_threshold = 300
        self.recognizer.dynamic_energy_threshold = True
        self.recognizer.dynamic_energy_adjustment_damping = 0.15
        self.recognizer.dynamic_energy_ratio = 1.5
        self.recognizer.pause_threshold = 0.8
        self.recognizer.operation_timeout = None
        self.recognizer.phrase_threshold = 0.3
        self.recognizer.non_speaking_duration = 0.8
        
        # ONLY Indonesian language configurations
        self.language_configs = {
            'indonesian': {
                'primary': 'id-ID',
                'alternatives': ['ms-MY']  # Malay sebagai fallback (mirip Indonesian)
            }
        }
    
    def recognize_sundanese_indonesian_only(self, audio_data, timeout: float = 10.0) -> Tuple[str, float, str]:
        """Recognize speech ONLY for Sundanese/Indonesian speakers"""
        start_time = time.time()
        
        # Method 1: Indonesian (utama untuk penutur Sunda)
        try:
            text = self.recognizer.recognize_google(
                audio_data, 
                language='id-ID',
                show_all=False
            )
            if text and len(text.strip()) > 0:
                processing_time = time.time() - start_time
                confidence = 0.9  # High confidence untuk Indonesian
                return text.strip(), confidence, 'indonesian'
        except sr.UnknownValueError:
            logger.debug("Indonesian recognition gagal - teu aya speech")
        except sr.RequestError as e:
            logger.warning(f"Error service Indonesian recognition: {e}")
        except Exception as e:
            logger.error(f"Error Indonesian recognition: {e}")
        
        # Method 2: Malay sebagai fallback (bahasa serupa Indonesian)
        try:
            text = self.recognizer.recognize_google(
                audio_data,
                language='ms-MY',
                show_all=False
            )
            if text and len(text.strip()) > 0:
                processing_time = time.time() - start_time
                return text.strip(), 0.7, 'malay_fallback'
        except:
            logger.debug("Malay fallback recognition gagal")
        
        # TIDAK ADA fallback ke bahasa lain - fokus Sunda/Indonesia saja
        return "", 0.0, "failed"

class SundaneseSTTProcessor:
    """Main STT processor khusus untuk bahasa Sunda dan Indonesia"""
    
    def __init__(self):
        self.stt_engine = SundaneseIndonesianSTTEngine()
        self.audio_processor = TelegramAudioProcessor()
        self.cache = {}  # Simple cache for repeated audio processing
        
        # Sundanese-Indonesian corrections dan mappings
        self.sundanese_indonesian_mapping = {
            # Mapping umum Sunda -> Indonesia
            'abdi': 'saya',
            'aing': 'saya', 
            'anjeun': 'anda',
            'maneh': 'kamu',
            'tiasa': 'bisa',
            'henteu': 'tidak',
            'teu': 'tidak',
            'parantos': 'sudah',
            'geus': 'sudah',
            'nuhun': 'terima kasih',
            'hatur nuhun': 'terima kasih',
            'punten': 'maaf',
            'hapunten': 'maaf',
            'kumaha': 'bagaimana',
            'naon': 'apa',
            'iraha': 'kapan',
            'saha': 'siapa',
            'dimana': 'di mana',
            'ka': 'ke',
            'di': 'di',
            'eta': 'itu',
            'ieu': 'ini',
            'nya': 'ya'
        }
        
        # Pattern umum Sunda yang sering muncul
        self.sundanese_patterns = [
            'kumaha damang',  # apa kabar
            'wilujeng enjing', # selamat pagi  
            'wilujeng sonten', # selamat sore
            'sim kuring',      # iya saya
            'teu nanaon',      # tidak apa-apa
            'mugia wilujeng'   # semoga selamat
        ]
    
    def detect_sundanese_context(self, text: str) -> bool:
        """Deteksi apakah text mengandung konteks Sunda"""
        text_lower = text.lower()
        
        # Check kata-kata kunci Sunda
        sundanese_keywords = ['abdi', 'anjeun', 'tiasa', 'henteu', 'teu', 'nuhun', 
                             'punten', 'kumaha', 'naon', 'iraha', 'saha', 'wilujeng']
        
        for keyword in sundanese_keywords:
            if keyword in text_lower:
                return True
        
        # Check pattern Sunda
        for pattern in self.sundanese_patterns:
            if pattern in text_lower:
                return True
                
        return False
    
    def apply_sundanese_indonesian_processing(self, text: str, confidence: float) -> str:
        """Process text untuk mempertahankan nuansa Sunda-Indonesia"""
        if confidence > 0.8:
            return text  # High confidence, minimal modification
        
        processed_text = text
        text_lower = text.lower()
        
        # Jika terdeteksi konteks Sunda, pertahankan kata-kata Sunda yang penting
        if self.detect_sundanese_context(text):
            logger.info("🏔️ Konteks Sunda terdeteksi, mempertahankan nuansa lokal")
            
            # Hanya perbaiki kata yang jelas salah recognition
            # Tapi pertahankan kata Sunda yang benar
            
            # Contoh: kalau STT salah dengar "abdi" jadi "ardi", koreksi ke "abdi"
            common_misrecognitions = {
                'ardi': 'abdi',
                'anjing': 'anjeun',  # Common STT mistake
                'tea': 'teu',
                'geus': 'geus',  # Keep as is
                'hatur': 'hatur nuhun'
            }
            
            for mistake, correction in common_misrecognitions.items():
                if mistake in text_lower:
                    processed_text = processed_text.replace(mistake, correction)
        
        return processed_text
    
    def calculate_audio_quality_score(self, file_path: str, audio_duration: float) -> float:
        """Calculate audio quality score for STT reliability estimation"""
        try:
            if not PYDUB_AVAILABLE:
                return 0.5  # Default score when can't analyze
            
            audio = AudioSegment.from_file(file_path)
            
            # Factors for quality score
            quality_factors = {
                'duration': 1.0,
                'volume': 1.0,
                'sample_rate': 1.0,
                'noise_level': 1.0
            }
            
            # Duration factor (optimal 1-30 seconds)
            if 1 <= audio_duration <= 30:
                quality_factors['duration'] = 1.0
            elif audio_duration < 1:
                quality_factors['duration'] = 0.3
            else:
                quality_factors['duration'] = max(0.1, 1.0 - (audio_duration - 30) / 100)
            
            # Volume factor
            max_volume = audio.max_dBFS
            if -20 <= max_volume <= -3:  # Optimal range
                quality_factors['volume'] = 1.0
            elif max_volume < -40:  # Too quiet
                quality_factors['volume'] = 0.3
            elif max_volume > -3:  # Too loud/clipping
                quality_factors['volume'] = 0.5
            else:
                quality_factors['volume'] = 0.7
            
            # Sample rate factor
            if audio.frame_rate >= 16000:
                quality_factors['sample_rate'] = 1.0
            elif audio.frame_rate >= 8000:
                quality_factors['sample_rate'] = 0.8
            else:
                quality_factors['sample_rate'] = 0.5
            
            # Calculate weighted average
            total_score = sum(quality_factors.values()) / len(quality_factors)
            return min(1.0, max(0.1, total_score))
            
        except Exception as e:
            logger.warning(f"Error ngitung quality score: {e}")
            return 0.5
    
    def process_telegram_voice(self, file_path: str, user_id: Optional[str] = None) -> STTResult:
        """Process Telegram voice message khusus Sunda-Indonesia"""
        start_time = time.time()
        
        try:
            logger.info(f"🎤 Processing voice message Sunda-Indonesia: {file_path}")
            
            # Validate audio file
            validation = self.audio_processor.validate_audio_file(file_path)
            if not validation['valid']:
                return STTResult(
                    text="",
                    confidence=0.0,
                    language_detected="unknown",
                    processing_time=time.time() - start_time,
                    audio_duration=0.0,
                    quality_score=0.0,
                    error_message=f"❌ {validation['error']}"
                )
            
            audio_duration = validation.get('duration', 0.0)
            logger.info(f"📊 Audio info: {audio_duration:.1f}s, {validation['format']}")
            
            # Check cache first
            file_hash = f"{file_path}_{os.path.getmtime(file_path)}"
            if file_hash in self.cache:
                logger.info("📋 Ngagunakeun cached STT result")
                cached_result = self.cache[file_hash]
                cached_result.processing_time = time.time() - start_time
                return cached_result
            
            # Preprocess audio
            processed_file = self.audio_processor.preprocess_audio(file_path)
            
            # Load audio for recognition
            try:
                with sr.AudioFile(processed_file) as source:
                    # Adjust for ambient noise
                    self.stt_engine.recognizer.adjust_for_ambient_noise(source, duration=0.5)
                    audio_data = self.stt_engine.recognizer.record(source)
                
                logger.info("🔍 Starting speech recognition (Sunda-Indonesia only)...")
                
                # Recognize dengan fokus Sunda-Indonesia saja
                recognized_text, confidence, language_detected = self.stt_engine.recognize_sundanese_indonesian_only(audio_data)
                
                if not recognized_text:
                    return STTResult(
                        text="",
                        confidence=0.0,
                        language_detected="failed",
                        processing_time=time.time() - start_time,
                        audio_duration=audio_duration,
                        quality_score=0.1,
                        error_message="❌ Teu tiasa ngadéngé sora. Cobi deui leuwih jelas."
                    )
                
                # Apply Sundanese-Indonesian processing
                processed_text = self.apply_sundanese_indonesian_processing(recognized_text, confidence)
                
                # Calculate quality score
                quality_score = self.calculate_audio_quality_score(processed_file, audio_duration)
                
                # Adjust confidence based on quality
                final_confidence = min(1.0, confidence * (0.5 + 0.5 * quality_score))
                
                processing_time = time.time() - start_time
                
                result = STTResult(
                    text=processed_text,
                    confidence=final_confidence,
                    language_detected=language_detected,
                    processing_time=processing_time,
                    audio_duration=audio_duration,
                    quality_score=quality_score
                )
                
                # Cache successful results
                if final_confidence > 0.3:
                    self.cache[file_hash] = result
                    # Limit cache size
                    if len(self.cache) > 100:
                        oldest_key = next(iter(self.cache))
                        del self.cache[oldest_key]
                
                logger.info(f"✅ STT réngsé: '{processed_text}' (confidence: {final_confidence:.2f})")
                return result
                
            finally:
                # Cleanup processed file if different from original
                if processed_file != file_path and os.path.exists(processed_file):
                    try:
                        os.remove(processed_file)
                    except:
                        pass
            
        except sr.UnknownValueError:
            return STTResult(
                text="",
                confidence=0.0,
                language_detected="unknown",
                processing_time=time.time() - start_time,
                audio_duration=audio_duration,
                quality_score=0.2,
                error_message="❌ Teu tiasa ngadéngé sora. Cobi nyarios leuwih jelas atawa laun."
            )
        
        except sr.RequestError as e:
            logger.error(f"STT service error: {e}")
            return STTResult(
                text="",
                confidence=0.0,
                language_detected="error",
                processing_time=time.time() - start_time,
                audio_duration=audio_duration,
                quality_score=0.0,
                error_message=f"❌ Error layanan recognition: {str(e)}"
            )
        
        except Exception as e:
            logger.error(f"STT processing error: {e}")
            return STTResult(
                text="",
                confidence=0.0,
                language_detected="error",
                processing_time=time.time() - start_time,
                audio_duration=audio_duration,
                quality_score=0.0,
                error_message=f"❌ Error ngolah audio: {str(e)}"
            )
    
    def process_telegram_voice_async(self, file_path: str, user_id: Optional[str] = None) -> STTResult:
        """Async wrapper for voice processing (can be extended for true async)"""
        return self.process_telegram_voice(file_path, user_id)
    
    def get_processing_stats(self) -> Dict[str, any]:
        """Get processing statistics for monitoring"""
        return {
            'cache_size': len(self.cache),
            'supported_formats': self.audio_processor.supported_formats,
            'supported_languages': ['indonesian', 'sundanese'],
            'target_sample_rate': self.audio_processor.target_sample_rate,
            'sundanese_keywords': len(self.sundanese_indonesian_mapping),
            'recognizer_config': {
                'energy_threshold': self.stt_engine.recognizer.energy_threshold,
                'pause_threshold': self.stt_engine.recognizer.pause_threshold,
                'dynamic_energy_threshold': self.stt_engine.recognizer.dynamic_energy_threshold
            }
        }
    
    def clear_cache(self):
        """Clear STT cache"""
        self.cache.clear()
        logger.info("🧹 STT cache dibersihkeun")

# Initialize main STT processor
stt_processor = SundaneseSTTProcessor()

# Backward compatibility function
def speech_to_text_indonesian(audio_file_path: str, user_id: Optional[str] = None) -> str:
    """Enhanced STT khusus Sunda-Indonesia"""
    try:
        result = stt_processor.process_telegram_voice(audio_file_path, user_id)
        
        if result.error_message:
            return result.error_message
        
        if result.text:
            # Add confidence indicator for user feedback
            if result.confidence > 0.8:
                confidence_emoji = "🎯"  # High confidence
            elif result.confidence > 0.5:
                confidence_emoji = "👍"  # Medium confidence
            else:
                confidence_emoji = "🤔"  # Low confidence
            
            # Format result with metadata untuk user experience yang lebih baik
            formatted_result = result.text
            
            # Add processing info kalau confidence rendah
            if result.confidence < 0.5:
                formatted_result += f" {confidence_emoji} (kualitas audio: {result.quality_score:.1f})"
            
            return formatted_result
        
        return "❌ Teu tiasa ngadéngé sora. Cobi deui leuwih jelas."
        
    except Exception as e:
        logger.error(f"Error di speech_to_text_indonesian: {e}")
        return f"❌ Error: {str(e)}"

# Enhanced public API functions
def process_voice_message_enhanced(file_path: str, user_id: Optional[str] = None) -> Dict[str, any]:
    """Enhanced voice processing dengan detailed results khusus Sunda-Indonesia"""
    result = stt_processor.process_telegram_voice(file_path, user_id)
    
    return {
        'text': result.text,
        'confidence': result.confidence,
        'language': result.language_detected,
        'duration': result.audio_duration,
        'quality': result.quality_score,
        'processing_time': result.processing_time,
        'success': bool(result.text and not result.error_message),
        'error': result.error_message,
        'is_sundanese_context': stt_processor.detect_sundanese_context(result.text) if result.text else False
    }

def get_stt_stats() -> Dict[str, any]:
    """Get STT processing statistics"""
    return stt_processor.get_processing_stats()

def clear_stt_cache():
    """Clear STT cache"""
    stt_processor.clear_cache()

# Test functions for development
def test_stt_with_sample_files():
    """Test STT dengan sample audio Sunda-Indonesia"""
    test_files = [
        "test_samples/salam_sunda.ogg",
        "test_samples/pertanyaan_indonesia.wav", 
        "test_samples/campuran_sunda_indonesia.mp3"
    ]
    
    logger.info("🧪 Testing Enhanced STT Sunda-Indonesia...")
    
    for test_file in test_files:
        if os.path.exists(test_file):
            logger.info(f"\n🎵 Testing: {test_file}")
            result = process_voice_message_enhanced(test_file)
            
            logger.info(f"📝 Text: {result['text']}")
            logger.info(f"🎯 Confidence: {result['confidence']:.2f}")
            logger.info(f"🌏 Language: {result['language']}")
            logger.info(f"⏱️ Duration: {result['duration']:.1f}s")
            logger.info(f"📊 Quality: {result['quality']:.2f}")
            logger.info(f"⚡ Processing: {result['processing_time']:.2f}s")
            logger.info(f"🏔️ Sundanese context: {result['is_sundanese_context']}")
            logger.info(f"✅ Success: {result['success']}")
            
            if result['error']:
                logger.error(f"❌ Error: {result['error']}")
        else:
            logger.warning(f"⚠️ Test file teu kapendak: {test_file}")

if __name__ == "__main__":
    # Test enhanced STT functionality
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    print("🚀 Enhanced STT khusus Sundanese-Indonesian Telegram Chatbot")
    print("=" * 60)
    
    # Show configuration
    stats = get_stt_stats()
    print(f"📊 Configuration:")
    print(f"   Supported formats: {stats['supported_formats']}")
    print(f"   Supported languages: {stats['supported_languages']}")
    print(f"   Target sample rate: {stats['target_sample_rate']} Hz")
    print(f"   Sundanese keywords: {stats['sundanese_keywords']}")
    print(f"   Cache size: {stats['cache_size']}")
    
    # Run tests kalau sample files ada
    test_stt_with_sample_files()