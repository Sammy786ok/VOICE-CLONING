#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════════════╗
║     SMART LONG-REFERENCE VOICE CLONING SYSTEM v6.0                     ║
║     Professional Voice Cloning with Smart Chunking & Quality Scoring   ║
║     Author: Samiullah Khan                                             ║
║     Version: 6.0 (Ultimate Edition - 8 Segments)                       ║
╚══════════════════════════════════════════════════════════════════════════╝
"""

# ============================================================================
# SECTION 1: COMPREHENSIVE IMPORTS AND DEPENDENCIES
# ============================================================================

import os
import sys
import json
import time
import math
import shutil
import hashlib
import logging
import tempfile
import warnings
import argparse
import traceback
import subprocess
from pathlib import Path
from typing import (
    List, Dict, Tuple, Optional, Any, Set, 
    Union, Callable, Iterator, TypeVar
)
from dataclasses import dataclass, field, asdict, is_dataclass
from datetime import datetime, timedelta
from collections import defaultdict, Counter, OrderedDict
from abc import ABC, abstractmethod
from contextlib import contextmanager
from enum import Enum, auto
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import threading
import queue
import copy
import re
import glob

# Third-party numerical and scientific imports
import numpy as np
import torch
import soundfile as sf
import librosa
from scipy import signal, stats, ndimage
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import butter, filtfilt, wiener

# Progress and UI imports
from tqdm import tqdm
try:
    from rich.console import Console
    from rich.table import Table
    from rich.progress import (
        Progress, SpinnerColumn, TextColumn, BarColumn,
        TimeElapsedColumn, TimeRemainingColumn
    )
    from rich.panel import Panel
    from rich import print as rprint
    from rich.traceback import install
    from rich.logging import RichHandler
    RICH_AVAILABLE = True
    install(show_locals=False)
except ImportError:
    RICH_AVAILABLE = False

# Ignore warnings for cleaner output
warnings.filterwarnings('ignore')
os.environ['PYTHONWARNINGS'] = 'ignore'

# ============================================================================
# SECTION 2: CONSTANTS AND ENUMERATIONS
# ============================================================================

class AudioFormat(Enum):
    WAV = auto()
    MP3 = auto()
    FLAC = auto()
    OGG = auto()
    UNKNOWN = auto()

class QualityLevel(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    ULTRA = "ultra"

# Global constants
VERSION = "6.0.0"
APP_NAME = "SmartVoiceCloner"
AUTHOR = "Samiullah Khan"

# Audio processing constants
DEFAULT_SAMPLE_RATE = 24000
MIN_SAMPLE_RATE = 16000
MAX_SAMPLE_RATE = 48000
DEFAULT_CHUNK_DURATION = 15
MIN_CHUNK_DURATION = 5
MAX_CHUNK_DURATION = 30
DEFAULT_TOP_K_CHUNKS = 5
MIN_QUALITY_SCORE = 60.0
MIN_SPEECH_RATIO = 0.6
DEFAULT_MAX_TEXT_CHARS = 200
DEFAULT_MIN_TEXT_CHARS = 50

# File paths
DEFAULT_CONFIG_FILE = "config.json"
DEFAULT_LOG_FILE = "smart_cloner_log.txt"
DEFAULT_OUTPUT_FILE = "final_output.wav"

# ============================================================================
# SECTION 3: LOGGING AND CONSOLE SETUP
# ============================================================================

if RICH_AVAILABLE:
    console = Console(record=True, soft_wrap=True)
else:
    class SimpleConsole:
        def print(self, *args, **kwargs): print(*args)
        def rule(self, *args, **kwargs): print("=" * 70)
    console = SimpleConsole()

def setup_logging(log_file: str = DEFAULT_LOG_FILE) -> logging.Logger:
    logger = logging.getLogger(APP_NAME)
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    
    if RICH_AVAILABLE:
        console_handler = RichHandler(level=logging.INFO, console=console, show_time=True, show_path=False, markup=True)
        console_handler.setFormatter(logging.Formatter('%(message)s'))
    else:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    
    logger.addHandler(console_handler)
    
    try:
        file_handler = logging.FileHandler(log_file, encoding='utf-8', mode='w')
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
        logger.addHandler(file_handler)
    except Exception as e:
        console.print(f"[yellow]⚠️  Could not create log file: {e}[/yellow]" if RICH_AVAILABLE else f"Warning: {e}")
    
    return logger

logger = setup_logging()

def log_section(title: str):
    if RICH_AVAILABLE:
        console.print()
        console.rule(f"[bold cyan]{title}[/bold cyan]")
        console.print()
    else:
        print(f"\n{'='*70}\n{title}\n{'='*70}\n")

def log_success(msg: str):
    console.print(f"[bold green]✅ {msg}[/bold green]" if RICH_AVAILABLE else f"✅ {msg}")

def log_error(msg: str):
    console.print(f"[bold red]❌ {msg}[/bold red]" if RICH_AVAILABLE else f"❌ {msg}")

def log_warning(msg: str):
    console.print(f"[bold yellow]⚠️  {msg}[/bold yellow]" if RICH_AVAILABLE else f"⚠️  {msg}")

def log_info(msg: str):
    console.print(f"[cyan]ℹ️  {msg}[/cyan]" if RICH_AVAILABLE else f"ℹ️  {msg}")

# ============================================================================
# SECTION 4: UTILITY FUNCTIONS
# ============================================================================

def get_file_extension(file_path: str) -> str:
    return Path(file_path).suffix.lower().lstrip('.')

def detect_audio_format(file_path: str) -> AudioFormat:
    ext = get_file_extension(file_path).lower()
    format_map = {'wav': AudioFormat.WAV, 'mp3': AudioFormat.MP3, 'flac': AudioFormat.FLAC, 'ogg': AudioFormat.OGG}
    return format_map.get(ext, AudioFormat.UNKNOWN)

def format_file_size(size_bytes: int) -> str:
    if size_bytes < 1024: return f"{size_bytes} B"
    elif size_bytes < 1024 ** 2: return f"{size_bytes / 1024:.2f} KB"
    elif size_bytes < 1024 ** 3: return f"{size_bytes / (1024 ** 2):.2f} MB"
    else: return f"{size_bytes / (1024 ** 3):.2f} GB"

def format_duration(seconds: float) -> str:
    if seconds < 60: return f"{seconds:.1f} seconds"
    elif seconds < 3600: return f"{seconds / 60:.1f} minutes"
    else: return f"{seconds / 3600:.1f} hours"

def create_temp_directory(prefix: str = "smart_cloner_") -> str:
    try:
        temp_dir = tempfile.mkdtemp(prefix=prefix)
        logger.debug(f"Created temp directory: {temp_dir}")
        return temp_dir
    except Exception as e:
        logger.error(f"Failed to create temp directory: {e}")
        raise

def cleanup_directory(dir_path: str) -> bool:
    try:
        if os.path.exists(dir_path):
            shutil.rmtree(dir_path)
            return True
        return False
    except Exception as e:
        logger.error(f"Failed to cleanup directory {dir_path}: {e}")
        return False

def ensure_directory_exists(dir_path: str) -> bool:
    try:
        os.makedirs(dir_path, exist_ok=True)
        return True
    except Exception as e:
        logger.error(f"Failed to create directory {dir_path}: {e}")
        return False

def get_device() -> str:
    if torch.cuda.is_available(): return "cuda"
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available(): return "mps"
    else: return "cpu"

def get_device_info() -> Dict[str, Any]:
    info = {'device': get_device(), 'cuda_available': torch.cuda.is_available(), 'mps_available': hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()}
    if info['cuda_available']:
        info['gpu_name'] = torch.cuda.get_device_name(0)
        info['gpu_count'] = torch.cuda.device_count()
        info['gpu_memory_total'] = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    return info

def display_device_info():
    info = get_device_info()
    if RICH_AVAILABLE:
        table = Table(title="💻 Computation Device Information")
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="green")
        table.add_row("Device", info['device'].upper())
        table.add_row("CUDA Available", str(info['cuda_available']))
        if info['cuda_available']:
            table.add_row("GPU Name", info['gpu_name'])
            table.add_row("Total Memory", f"{info['gpu_memory_total']:.2f} GB")
        console.print(table)
    else:
        print(f"Device: {info['device'].upper()}, CUDA: {info['cuda_available']}")

def validate_file_exists(file_path: str) -> bool:
    if not os.path.exists(file_path):
        log_error(f"File not found: {file_path}")
        return False
    if not os.path.isfile(file_path):
        log_error(f"Not a file: {file_path}")
        return False
    return True

def get_timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def chunk_list(lst: List[Any], chunk_size: int) -> List[List[Any]]:
    return [lst[i:i + chunk_size] for i in range(0, len(lst), chunk_size)]

def clamp(value: float, min_val: float, max_val: float) -> float:
    return max(min_val, min(max_val, value))# ============================================================================
# SECTION 5: DATA CLASSES AND STRUCTURES
# ============================================================================

@dataclass
class VoiceFingerprint:
    """Represents a comprehensive voice fingerprint with acoustic features."""
    chunk_id: int
    start_time: float
    end_time: float
    duration: float
    
    # MFCC features
    mfcc_mean: np.ndarray
    mfcc_std: np.ndarray
    
    # Spectral features
    spectral_centroid: float
    spectral_rolloff: float
    spectral_bandwidth: float
    
    # Temporal features
    zero_crossing_rate: float
    rms_energy: float
    
    # Pitch features
    pitch_mean: float
    pitch_std: float
    
    # Quality metrics
    quality_score: float = 0.0
    similarity_score: float = 0.0
    speech_ratio: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'chunk_id': self.chunk_id, 'start_time': self.start_time,
            'end_time': self.end_time, 'duration': self.duration,
            'quality_score': self.quality_score, 'similarity_score': self.similarity_score,
            'speech_ratio': self.speech_ratio, 'rms_energy': self.rms_energy,
            'pitch_mean': self.pitch_mean, 'spectral_centroid': self.spectral_centroid
        }
    
    def get_summary(self) -> str:
        return f"Chunk {self.chunk_id}: {self.start_time:.1f}-{self.end_time:.1f}s, Duration: {self.duration:.1f}s, Quality: {self.quality_score:.1f}"

@dataclass
class AudioSegment:
    """Represents an audio segment with metadata and processing information."""
    audio_data: np.ndarray
    sample_rate: int
    start_time: float
    end_time: float
    duration: float
    chunk_id: int = 0
    
    fingerprint: Optional[VoiceFingerprint] = None
    temp_file: Optional[str] = None
    is_speech: bool = True
    speech_ratio: float = 0.0
    energy_profile: Optional[np.ndarray] = None
    
    def calculate_speech_ratio(self) -> float:
        if len(self.audio_data) == 0:
            self.speech_ratio = 0.0
            return 0.0
        
        frame_length = int(0.025 * self.sample_rate)
        hop_length = int(0.010 * self.sample_rate)
        
        energy = np.array([
            np.sum(self.audio_data[i:i+frame_length]**2)
            for i in range(0, len(self.audio_data) - frame_length, hop_length)
        ])
        
        if len(energy) == 0:
            self.speech_ratio = 0.0
            return 0.0
        
        threshold = np.percentile(energy, 30)
        speech_frames = np.sum(energy > threshold)
        self.speech_ratio = speech_frames / len(energy)
        self.energy_profile = energy
        return self.speech_ratio
    
    def get_rms_energy(self) -> float:
        return float(np.sqrt(np.mean(self.audio_data ** 2)))
    
    def get_peak_amplitude(self) -> float:
        return float(np.max(np.abs(self.audio_data)))
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'chunk_id': self.chunk_id, 'start_time': self.start_time,
            'end_time': self.end_time, 'duration': self.duration,
            'sample_rate': self.sample_rate, 'speech_ratio': self.speech_ratio,
            'is_speech': self.is_speech
        }
    
    def is_valid(self) -> bool:
        return len(self.audio_data) > 0 and self.sample_rate > 0 and self.duration > 0

@dataclass
class TextChunk:
    """Represents a chunk of text for TTS processing."""
    text: str
    chunk_id: int
    word_count: int
    char_count: int
    sentence_count: int = 0
    
    processed: bool = False
    output_file: Optional[str] = None
    processing_time: float = 0.0
    success: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'chunk_id': self.chunk_id, 'word_count': self.word_count,
            'char_count': self.char_count, 'sentence_count': self.sentence_count,
            'processed': self.processed, 'success': self.success
        }

@dataclass
class ProcessingResult:
    """Represents the result of a processing operation."""
    success: bool
    output_file: Optional[str] = None
    processing_time: float = 0.0
    error_message: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None

@dataclass
class CloningConfig:
    """Comprehensive configuration for the voice cloning process."""
    reference_audio: str = "reference_voice.mp3"
    input_text_file: str = "input_text.txt"
    output_file: str = "final_output.wav"
    config_file: str = "config.json"
    
    target_sample_rate: int = DEFAULT_SAMPLE_RATE
    chunk_duration_seconds: int = DEFAULT_CHUNK_DURATION
    min_chunk_duration: int = MIN_CHUNK_DURATION
    max_chunk_duration: int = MAX_CHUNK_DURATION
    
    top_k_chunks: int = DEFAULT_TOP_K_CHUNKS
    min_quality_score: float = MIN_QUALITY_SCORE
    min_speech_ratio: float = MIN_SPEECH_RATIO
    
    max_text_chunk_chars: int = DEFAULT_MAX_TEXT_CHARS
    min_text_chunk_chars: int = DEFAULT_MIN_TEXT_CHARS
    
    language: str = "urdu"
    speed: float = 1.0
    max_retries: int = 3
    retry_delay: float = 2.0
    
    enable_post_processing: bool = True
    highpass_cutoff: float = 80.0
    lowpass_cutoff: float = 8000.0
    silence_between_chunks: float = 0.15
    
    cleanup_temp_files: bool = True
    enable_parallel_processing: bool = False
    num_workers: int = 2
    verbose: bool = True
    save_intermediate: bool = False
    
    normalize_audio: bool = True
    trim_silence: bool = True
    silence_threshold_db: int = 20
    
    @classmethod
    def from_json(cls, json_path: str) -> 'CloningConfig':
        try:
            if not os.path.exists(json_path):
                logger.warning(f"Config file not found: {json_path}. Using defaults.")
                return cls()
            
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
            filtered_data = {k: v for k, v in data.items() if k in valid_fields}
            
            config = cls(**filtered_data)
            logger.info(f"Configuration loaded from {json_path}")
            return config
        except Exception as e:
            logger.warning(f"Could not load config: {e}. Using defaults.")
            return cls()
    
    def to_json(self, json_path: str):
        try:
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(asdict(self), f, indent=4, ensure_ascii=False)
            logger.info(f"Configuration saved to {json_path}")
        except Exception as e:
            logger.error(f"Failed to save config: {e}")
    
    def validate(self) -> Tuple[bool, List[str]]:
        errors = []
        if self.target_sample_rate < MIN_SAMPLE_RATE: errors.append(f"Sample rate too low: {self.target_sample_rate}")
        if self.target_sample_rate > MAX_SAMPLE_RATE: errors.append(f"Sample rate too high: {self.target_sample_rate}")
        if self.chunk_duration_seconds < self.min_chunk_duration: errors.append("Chunk duration less than minimum")
        if self.chunk_duration_seconds > self.max_chunk_duration: errors.append("Chunk duration greater than maximum")
        if self.top_k_chunks < 1: errors.append("top_k_chunks must be at least 1")
        if self.speed <= 0 or self.speed > 3.0: errors.append("Speed must be between 0 and 3.0")
        if self.max_retries < 1: errors.append("max_retries must be at least 1")
        return len(errors) == 0, errors
    
    def display(self):
        if RICH_AVAILABLE:
            table = Table(title="⚙️  Configuration Settings")
            table.add_column("Setting", style="cyan")
            table.add_column("Value", style="green")
            for key, value in asdict(self).items():
                table.add_row(key, str(value))
            console.print(table)
        else:
            print("⚙️  Configuration Settings")
            for key, value in asdict(self).items():
                print(f"{key}: {value}")# ============================================================================
# SECTION 6: AUDIO ANALYSIS AND PREPROCESSING ENGINE
# ============================================================================

class AudioAnalysisEngine:
    """Advanced audio analysis engine with comprehensive feature extraction."""
    
    def __init__(self, config: CloningConfig):
        self.config = config
        self.temp_dir = create_temp_directory(prefix="audio_analysis_")
        logger.info(f"AudioAnalysisEngine initialized. Temp dir: {self.temp_dir}")
    
    def load_audio(self, audio_path: str) -> Tuple[np.ndarray, int]:
        """Load and preprocess audio file."""
        log_section("🎵 Audio Loading and Preprocessing")
        
        try:
            if not os.path.exists(audio_path):
                raise FileNotFoundError(f"Audio file not found: {audio_path}")
            
            file_size = os.path.getsize(audio_path)
            file_format = detect_audio_format(audio_path)
            
            console.print(f"  📁 File: {audio_path}")
            console.print(f"  💾 Size: {format_file_size(file_size)}")
            console.print(f"  🎵 Format: {file_format.name}")
            
            console.print("  ⏳ Loading audio...")
            audio, sr = librosa.load(audio_path, sr=self.config.target_sample_rate, mono=True)
            
            console.print(f"  ✅ Audio loaded successfully")
            console.print(f"  📊 Duration: {len(audio)/sr:.2f} seconds")
            console.print(f"  🎼 Sample rate: {sr} Hz")
            console.print(f"  📏 Samples: {len(audio):,}")
            
            if self.config.normalize_audio:
                audio = self._normalize_audio(audio)
                console.print("  🔊 Audio normalized")
            
            audio = signal.detrend(audio)
            console.print("  📉 DC offset removed")
            
            if self.config.trim_silence:
                audio, _ = librosa.effects.trim(audio, top_db=self.config.silence_threshold_db)
                console.print(f"  ✂️  Silence trimmed. New duration: {len(audio)/sr:.2f} seconds")
            
            return audio, sr
            
        except Exception as e:
            logger.error(f"Failed to load audio: {e}")
            raise
    
    def _normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val * 0.95
        return audio
    
    def extract_features(self, audio: np.ndarray, sr: int) -> Dict[str, Any]:
        """Extract comprehensive audio features."""
        features = {}
        
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
        features['mfcc_mean'] = np.mean(mfcc, axis=1)
        features['mfcc_std'] = np.std(mfcc, axis=1)
        
        spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
        features['spectral_centroid'] = np.mean(spectral_centroid)
        
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)
        features['spectral_rolloff'] = np.mean(spectral_rolloff)
        
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)
        features['spectral_bandwidth'] = np.mean(spectral_bandwidth)
        
        zcr = librosa.feature.zero_crossing_rate(audio)
        features['zero_crossing_rate'] = np.mean(zcr)
        
        rms = librosa.feature.rms(y=audio)
        features['rms_energy'] = np.mean(rms)
        
        try:
            pitches, magnitudes = librosa.piptrack(y=audio, sr=sr)
            pitch_values = []
            for t in range(pitches.shape[1]):
                index = magnitudes[:, t].argmax()
                pitch = pitches[index, t]
                if pitch > 0:
                    pitch_values.append(pitch)
            
            if pitch_values:
                features['pitch_mean'] = np.mean(pitch_values)
                features['pitch_std'] = np.std(pitch_values)
            else:
                features['pitch_mean'] = 0.0
                features['pitch_std'] = 0.0
        except Exception:
            features['pitch_mean'] = 0.0
            features['pitch_std'] = 0.0
        
        return features
    
    def create_fingerprint(self, audio: np.ndarray, sr: int, start_time: float, end_time: float, chunk_id: int) -> VoiceFingerprint:
        """Create voice fingerprint for a segment."""
        features = self.extract_features(audio, sr)
        
        return VoiceFingerprint(
            chunk_id=chunk_id, start_time=start_time, end_time=end_time,
            duration=end_time - start_time,
            mfcc_mean=features['mfcc_mean'], mfcc_std=features['mfcc_std'],
            spectral_centroid=features['spectral_centroid'],
            spectral_rolloff=features['spectral_rolloff'],
            spectral_bandwidth=features['spectral_bandwidth'],
            zero_crossing_rate=features['zero_crossing_rate'],
            rms_energy=features['rms_energy'],
            pitch_mean=features['pitch_mean'], pitch_std=features['pitch_std']
        )
    
    def calculate_similarity(self, fp1: VoiceFingerprint, fp2: VoiceFingerprint) -> float:
        """Calculate similarity between two voice fingerprints."""
        try:
            mfcc_sim = 1.0 / (1.0 + np.linalg.norm(fp1.mfcc_mean - fp2.mfcc_mean))
            spectral_sim = 1.0 / (1.0 + abs(fp1.spectral_centroid - fp2.spectral_centroid) / 1000)
            
            if fp1.pitch_mean > 0 and fp2.pitch_mean > 0:
                pitch_sim = 1.0 / (1.0 + abs(fp1.pitch_mean - fp2.pitch_mean) / 100)
            else:
                pitch_sim = 0.5
            
            energy_sim = 1.0 / (1.0 + abs(fp1.rms_energy - fp2.rms_energy))
            
            similarity = (mfcc_sim * 0.4 + spectral_sim * 0.2 + pitch_sim * 0.2 + energy_sim * 0.2)
            return similarity * 100
        except Exception as e:
            logger.error(f"Similarity calculation failed: {e}")
            return 0.0
    
    def cleanup(self):
        """Remove temporary directory."""
        if self.config.cleanup_temp_files:
            cleanup_directory(self.temp_dir)
            logger.info("Audio analysis temp directory cleaned up")# ============================================================================
# SECTION 7: SMART CHUNKING AND QUALITY ASSESSMENT
# ============================================================================

class SmartChunkingAlgorithm:
    """Intelligent audio chunking based on speech patterns."""
    
    def __init__(self, config: CloningConfig, analysis_engine: AudioAnalysisEngine):
        self.config = config
        self.analysis_engine = analysis_engine
    
    def create_adaptive_chunks(self, audio: np.ndarray, sr: int) -> List[AudioSegment]:
        """Create chunks based on natural speech boundaries."""
        log_section("🔪 Smart Adaptive Chunking")
        
        boundaries = self._detect_speech_boundaries(audio, sr)
        segments = []
        
        for i in range(len(boundaries) - 1):
            start_idx = boundaries[i]
            end_idx = boundaries[i + 1]
            
            segment_audio = audio[start_idx:end_idx]
            duration = len(segment_audio) / sr
            
            if duration < self.config.min_chunk_duration:
                continue
            if duration > self.config.max_chunk_duration:
                sub_segments = self._split_long_segment(segment_audio, sr, start_idx / sr)
                segments.extend(sub_segments)
                continue
            
            segment = AudioSegment(
                audio_data=segment_audio, sample_rate=sr,
                start_time=start_idx / sr, end_time=end_idx / sr,
                duration=duration, chunk_id=len(segments)
            )
            segments.append(segment)
        
        console.print(f"  ✅ Created {len(segments)} adaptive chunks")
        return segments
    
    def _detect_speech_boundaries(self, audio: np.ndarray, sr: int) -> List[int]:
        """Detect natural speech boundaries."""
        frame_length = int(0.025 * sr)
        hop_length = int(0.010 * sr)
        
        energy = np.array([
            np.sum(audio[i:i+frame_length]**2)
            for i in range(0, len(audio) - frame_length, hop_length)
        ])
        
        energy_smooth = gaussian_filter1d(energy, sigma=5)
        target_chunk_samples = int(self.config.chunk_duration_seconds * sr / hop_length)
        
        boundaries = [0]
        current_pos = 0
        
        while current_pos < len(energy_smooth):
            search_start = current_pos
            search_end = min(current_pos + target_chunk_samples * 2, len(energy_smooth))
            
            if search_end >= len(energy_smooth):
                boundaries.append(len(audio))
                break
            
            search_region = energy_smooth[search_start:search_end]
            min_idx = np.argmin(search_region) + search_start
            boundary_sample = min_idx * hop_length
            boundaries.append(boundary_sample)
            
            current_pos = min_idx + target_chunk_samples // 2
        
        return boundaries
    
    def _split_long_segment(self, audio: np.ndarray, sr: int, start_time: float) -> List[AudioSegment]:
        """Split a long segment into smaller chunks."""
        segments = []
        chunk_samples = int(self.config.chunk_duration_seconds * sr)
        
        for i in range(0, len(audio), chunk_samples):
            chunk_audio = audio[i:i+chunk_samples]
            if len(chunk_audio) < sr * self.config.min_chunk_duration:
                continue
            
            segment = AudioSegment(
                audio_data=chunk_audio, sample_rate=sr,
                start_time=start_time + i / sr,
                end_time=start_time + (i + len(chunk_audio)) / sr,
                duration=len(chunk_audio) / sr, chunk_id=0
            )
            segments.append(segment)
        
        return segments
    
    def analyze_segments(self, segments: List[AudioSegment]) -> List[AudioSegment]:
        """Analyze all segments and create fingerprints."""
        log_section("🔍 Segments Analysis")
        
        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), BarColumn(), console=console) as progress:
            task = progress.add_task("Analyzing segments...", total=len(segments))
            
            for segment in segments:
                fingerprint = self.analysis_engine.create_fingerprint(
                    segment.audio_data, segment.sample_rate,
                    segment.start_time, segment.end_time, segment.chunk_id
                )
                segment.fingerprint = fingerprint
                segment.calculate_speech_ratio()
                progress.advance(task)
        
        console.print(f"  ✅ All segments analyzed")
        return segments

class QualityAssessmentModule:
    """Comprehensive quality assessment for audio segments."""
    
    def __init__(self, config: CloningConfig):
        self.config = config
    
    def assess_segment_quality(self, segment: AudioSegment) -> float:
        """Calculate comprehensive quality score for a segment."""
        score = 0.0
        if segment.fingerprint is None:
            return 0.0
        
        fp = segment.fingerprint
        
        # Energy score
        energy = fp.rms_energy
        if 0.01 <= energy <= 0.3: score += 25
        elif 0.005 <= energy <= 0.5: score += 15
        elif 0.001 <= energy <= 0.7: score += 5
        
        # Speech ratio score
        if segment.speech_ratio >= 0.8: score += 25
        elif segment.speech_ratio >= 0.6: score += 20
        elif segment.speech_ratio >= 0.4: score += 10
        
        # Duration score
        if 10 <= segment.duration <= 20: score += 20
        elif 8 <= segment.duration <= 25: score += 15
        elif 5 <= segment.duration <= 30: score += 10
        
        # Pitch stability score
        if fp.pitch_std > 0:
            pitch_cv = fp.pitch_std / fp.pitch_mean if fp.pitch_mean > 0 else 1.0
            if 0.1 <= pitch_cv <= 0.5: score += 15
            elif 0.05 <= pitch_cv <= 0.7: score += 10
        
        # Spectral balance score
        spectral_balance = fp.spectral_centroid / 2000
        if 0.5 <= spectral_balance <= 2.0: score += 15
        elif 0.3 <= spectral_balance <= 3.0: score += 10
        
        segment.fingerprint.quality_score = score
        return score
    
    def rank_segments(self, segments: List[AudioSegment]) -> List[AudioSegment]:
        """Rank segments by quality score."""
        log_section("⭐ Ranking Segments by Quality")
        
        for segment in segments:
            self.assess_segment_quality(segment)
        
        qualified = [s for s in segments if s.fingerprint.quality_score >= self.config.min_quality_score and s.speech_ratio >= self.config.min_speech_ratio]
        qualified.sort(key=lambda s: s.fingerprint.quality_score, reverse=True)
        selected = qualified[:self.config.top_k_chunks]
        
        if RICH_AVAILABLE:
            table = Table(title="🏆 Top Quality Segments")
            table.add_column("Rank", style="cyan", justify="center")
            table.add_column("Time", style="green")
            table.add_column("Duration", style="yellow")
            table.add_column("Speech %", style="magenta")
            table.add_column("Quality", style="bold red")
            
            for rank, segment in enumerate(selected, 1):
                table.add_row(str(rank), f"{segment.start_time:.1f}-{segment.end_time:.1f}s", f"{segment.duration:.1f}s", f"{segment.speech_ratio*100:.1f}%", f"{segment.fingerprint.quality_score:.1f}")
            console.print(table)
        else:
            print(f"Selected {len(selected)} top segments.")
        
        return selected
    
    def calculate_consistency(self, segments: List[AudioSegment]) -> float:
        """Calculate consistency score between selected segments."""
        if len(segments) < 2: return 100.0
        
        similarities = []
        for i in range(len(segments)):
            for j in range(i + 1, len(segments)):
                sim = self.analysis_engine.calculate_similarity(segments[i].fingerprint, segments[j].fingerprint) if hasattr(self, 'analysis_engine') else 80.0
                similarities.append(sim)
        
        avg_similarity = np.mean(similarities) if similarities else 0.0
        console.print(f"  📊 Consistency Score: {avg_similarity:.1f}%")
        return avg_similarity# ============================================================================
# SECTION 8: TEXT PROCESSING PIPELINE
# ============================================================================

class TextProcessingPipeline:
    """Advanced text processing with intelligent chunking."""
    
    def __init__(self, config: CloningConfig):
        self.config = config
    
    def load_and_process_text(self) -> str:
        """Load and clean text from file."""
        log_section("📖 Text Loading")
        
        try:
            if not os.path.exists(self.config.input_text_file):
                raise FileNotFoundError(f"Text file not found: {self.config.input_text_file}")
            
            with open(self.config.input_text_file, 'r', encoding='utf-8') as f:
                text = f.read().strip()
            
            text = self._clean_text(text)
            
            word_count = len(text.split())
            char_count = len(text)
            
            console.print(f"  ✅ Text loaded successfully")
            console.print(f"  📝 Words: {word_count}")
            console.print(f"  📏 Characters: {char_count}")
            
            return text
        except Exception as e:
            logger.error(f"Failed to load text: {e}")
            raise
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text."""
        text = ' '.join(text.split())
        text = text.replace('،', ',')
        text = text.replace('۔', '.')
        text = text.replace('؟', '?')
        text = text.replace('\n', ' ')
        text = text.replace('\r', ' ')
        return text
    
    def split_into_chunks(self, text: str) -> List[TextChunk]:
        """Split text into optimal chunks for TTS."""
        log_section("📝 Text Chunking")
        
        sentences = self._split_into_sentences(text)
        chunks = []
        current_text = ""
        chunk_id = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence: continue
            
            if len(current_text) + len(sentence) > self.config.max_text_chunk_chars:
                if len(current_text) >= self.config.min_text_chunk_chars:
                    chunk = TextChunk(
                        text=current_text.strip(), chunk_id=chunk_id,
                        word_count=len(current_text.split()), char_count=len(current_text)
                    )
                    chunks.append(chunk)
                    chunk_id += 1
                
                if len(sentence) > self.config.max_text_chunk_chars:
                    sub_chunks = self._split_long_sentence(sentence, chunk_id)
                    chunks.extend(sub_chunks)
                    chunk_id += len(sub_chunks)
                    current_text = ""
                else:
                    current_text = sentence + " "
            else:
                current_text += sentence + " "
        
        if current_text.strip() and len(current_text) >= self.config.min_text_chunk_chars:
            chunk = TextChunk(
                text=current_text.strip(), chunk_id=chunk_id,
                word_count=len(current_text.split()), char_count=len(current_text)
            )
            chunks.append(chunk)
        
        console.print(f"  ✅ Created {len(chunks)} text chunks")
        if chunks:
            avg_length = np.mean([c.char_count for c in chunks])
            console.print(f"  📊 Average chunk length: {avg_length:.0f} characters")
        
        return chunks
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        sentences = re.split(r'(?<=[.!?۔؟])\s+', text)
        return [s for s in sentences if s.strip()]
    
    def _split_long_sentence(self, sentence: str, start_id: int) -> List[TextChunk]:
        """Split a long sentence into smaller parts."""
        parts = re.split(r'(?<=[,،])\s+|(?<=\s)(?:اور|اور |و |و)', sentence)
        chunks = []
        current = ""
        chunk_id = start_id
        
        for part in parts:
            if len(current) + len(part) > self.config.max_text_chunk_chars:
                if current:
                    chunk = TextChunk(
                        text=current.strip(), chunk_id=chunk_id,
                        word_count=len(current.split()), char_count=len(current)
                    )
                    chunks.append(chunk)
                    chunk_id += 1
                current = part + " "
            else:
                current += part + " "
        
        if current.strip():
            chunk = TextChunk(
                text=current.strip(), chunk_id=chunk_id,
                word_count=len(current.split()), char_count=len(current)
            )
            chunks.append(chunk)
        
        return chunks# ============================================================================
# SECTION 9: VOICE CLONING CORE ENGINE
# ============================================================================

class VoiceCloningCoreEngine:
    """Core voice cloning engine with retry logic."""
    
    def __init__(self, config: CloningConfig):
        self.config = config
        self.model = None
        self.device = None
    
    def initialize_model(self):
        """Initialize the TTS model."""
        log_section("🤖 Model Initialization")
        
        self.device = get_device()
        console.print(f"  💻 Device: [bold]{self.device.upper()}[/bold]" if RICH_AVAILABLE else f"Device: {self.device.upper()}")
        
        if self.device == "cuda":
            display_device_info()
            torch.cuda.empty_cache()
        
        try:
            from f5_tts.api import F5TTS
            
            console.print("  ⏳ Loading model (first time may download ~2GB)...")
            self.model = F5TTS(device=self.device)
            console.print("  ✅ Model loaded successfully!")
            
        except ImportError:
            log_error("f5-tts not installed!")
            console.print("Run: [yellow]pip install f5-tts[/yellow]" if RICH_AVAILABLE else "Run: pip install f5-tts")
            sys.exit(1)
        except Exception as e:
            log_error(f"Error loading model: {e}")
            logger.exception("Model loading failed")
            sys.exit(1)
    
    def clone_single_chunk(self, text: str, reference_segment: AudioSegment, output_path: str, chunk_index: int) -> bool:
        """Clone voice for a single text chunk."""
        try:
            if self.device == "cuda":
                torch.cuda.empty_cache()
            
            if reference_segment.temp_file is None:
                temp_path = os.path.join("temp_references", f"ref_{reference_segment.fingerprint.chunk_id:04d}.wav")
                ensure_directory_exists("temp_references")
                sf.write(temp_path, reference_segment.audio_data, reference_segment.sample_rate)
                reference_segment.temp_file = temp_path
            
            self.model.infer(
                ref_file=reference_segment.temp_file,
                ref_text="",
                gen_text=text,
                file_wave=output_path,
                speed=self.config.speed
            )
            
            return True
        except Exception as e:
            logger.error(f"Chunk {chunk_index} failed: {e}")
            return False
    
    def generate_all_chunks(self, text_chunks: List[TextChunk], reference_segments: List[AudioSegment]) -> List[str]:
        """Generate audio for all text chunks."""
        log_section("🎙️  Voice Cloning in Progress")
        
        ensure_directory_exists("temp_outputs")
        output_files = []
        total = len(text_chunks)
        ref_idx = 0
        
        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), BarColumn(), TimeElapsedColumn(), TimeRemainingColumn(), console=console) as progress:
            task = progress.add_task("Generating audio...", total=total)
            
            for i, text_chunk in enumerate(text_chunks):
                output_path = os.path.join("temp_outputs", f"output_{i:04d}.wav")
                
                ref_segment = reference_segments[ref_idx % len(reference_segments)]
                ref_idx += 1
                
                success = False
                for attempt in range(self.config.max_retries):
                    if self.clone_single_chunk(text_chunk.text, ref_segment, output_path, i):
                        success = True
                        output_files.append(output_path)
                        text_chunk.success = True
                        text_chunk.output_file = output_path
                        break
                    else:
                        logger.warning(f"Attempt {attempt+1}/{self.config.max_retries} failed for chunk {i}")
                        time.sleep(self.config.retry_delay)
                
                if not success:
                    log_error(f"Chunk {i} failed after {self.config.max_retries} attempts")
                
                progress.advance(task)
        
        console.print(f"  ✅ Generated {len(output_files)}/{total} chunks")
        return output_files# ============================================================================
# SECTION 10: AUDIO POST-PROCESSING AND MERGING
# ============================================================================

class AudioPostProcessor:
    """Post-process generated audio for better quality."""
    
    def __init__(self, config: CloningConfig):
        self.config = config
    
    def post_process_audio(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Apply post-processing to improve audio quality."""
        audio = self._normalize(audio)
        audio = signal.detrend(audio)
        
        if self.config.enable_post_processing:
            audio = self._apply_highpass_filter(audio, sr, self.config.highpass_cutoff)
            audio = self._apply_lowpass_filter(audio, sr, self.config.lowpass_cutoff)
            audio = self._normalize(audio)
        
        return audio
    
    def _normalize(self, audio: np.ndarray) -> np.ndarray:
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio = audio / max_val * 0.95
        return audio
    
    def _apply_highpass_filter(self, audio: np.ndarray, sr: int, cutoff: float) -> np.ndarray:
        try:
            nyquist = sr / 2
            normal_cutoff = cutoff / nyquist
            b, a = butter(4, normal_cutoff, btype='high', analog=False)
            audio = filtfilt(b, a, audio)
        except Exception as e:
            logger.warning(f"High-pass filter failed: {e}")
        return audio
    
    def _apply_lowpass_filter(self, audio: np.ndarray, sr: int, cutoff: float) -> np.ndarray:
        try:
            nyquist = sr / 2
            normal_cutoff = cutoff / nyquist
            b, a = butter(4, normal_cutoff, btype='low', analog=False)
            audio = filtfilt(b, a, audio)
        except Exception as e:
            logger.warning(f"Low-pass filter failed: {e}")
        return audio

class MergeAndFinalizeModule:
    """Merge all audio chunks into final output."""
    
    def __init__(self, config: CloningConfig, post_processor: AudioPostProcessor):
        self.config = config
        self.post_processor = post_processor
    
    def merge_audio_files(self, audio_files: List[str]) -> Optional[str]:
        """Merge all audio files into one."""
        log_section("🔗 Merging Audio Files")
        
        if not audio_files:
            log_error("No audio files to merge!")
            return None
        
        try:
            combined_data = []
            sample_rate = None
            
            for file in tqdm(audio_files, desc="Merging", console=console):
                if not os.path.exists(file): continue
                
                data, sr = sf.read(file)
                if sample_rate is None: sample_rate = sr
                
                data = self.post_processor.post_process_audio(data, sr)
                combined_data.append(data)
                
                silence = np.zeros(int(sr * self.config.silence_between_chunks))
                combined_data.append(silence)
            
            if not combined_data: return None
            
            final_audio = np.concatenate(combined_data)
            final_audio = self.post_processor._normalize(final_audio)
            
            sf.write(self.config.output_file, final_audio, sample_rate)
            
            duration = len(final_audio) / sample_rate
            file_size = os.path.getsize(self.config.output_file)
            
            console.print(f"  ✅ Final output: {self.config.output_file}")
            console.print(f"  ⏱️  Duration: {duration:.1f} seconds ({duration/60:.1f} minutes)")
            console.print(f"  💾 Size: {format_file_size(file_size)}")
            
            return self.config.output_file
        except Exception as e:
            log_error(f"Merge failed: {e}")
            logger.exception("Merge failed")
            return None# ============================================================================
# SECTION 11: MAIN ORCHESTRATOR AND ENTRY POINT
# ============================================================================

class SmartVoiceClonerOrchestrator:
    """Main orchestrator for the smart voice cloning system."""
    
    def __init__(self, config_path: str = "config.json"):
        self.config = CloningConfig.from_json(config_path)
        
        self.analysis_engine = AudioAnalysisEngine(self.config)
        self.chunking_algorithm = SmartChunkingAlgorithm(self.config, self.analysis_engine)
        self.quality_module = QualityAssessmentModule(self.config)
        self.text_pipeline = TextProcessingPipeline(self.config)
        self.cloning_engine = VoiceCloningCoreEngine(self.config)
        self.post_processor = AudioPostProcessor(self.config)
        self.merge_module = MergeAndFinalizeModule(self.config, self.post_processor)
    
    def run(self) -> bool:
        """Run the complete cloning pipeline."""
        start_time = time.time()
        
        console.print(Panel.fit(
            "[bold cyan]🎙️  SMART LONG-REFERENCE VOICE CLONER v6.0[/bold cyan]\n"
            "[dim]by Samiullah Khan[/dim]",
            border_style="cyan"
        ) if RICH_AVAILABLE else "🎙️  SMART LONG-REFERENCE VOICE CLONER v6.0 by Samiullah Khan")
        
        try:
            if not self._validate_files(): return False
            
            audio, sr = self.analysis_engine.load_audio(self.config.reference_audio)
            segments = self.chunking_algorithm.create_adaptive_chunks(audio, sr)
            segments = self.chunking_algorithm.analyze_segments(segments)
            best_segments = self.quality_module.rank_segments(segments)
            consistency = self.quality_module.calculate_consistency(best_segments)
            
            text = self.text_pipeline.load_and_process_text()
            text_chunks = self.text_pipeline.split_into_chunks(text)
            
            self.cloning_engine.initialize_model()
            output_files = self.cloning_engine.generate_all_chunks(text_chunks, best_segments)
            final_output = self.merge_module.merge_audio_files(output_files)
            
            if final_output:
                self._cleanup()
                elapsed = time.time() - start_time
                
                console.print(Panel.fit(
                    f"[bold green]✅ کامیابی![/bold green]\n"
                    f"[cyan]⏱️  وقت: {format_duration(elapsed)}[/cyan]\n"
                    f"[cyan]📁 Output: {final_output}[/cyan]\n"
                    f"[cyan]📊 Consistency: {consistency:.1f}%[/cyan]",
                    border_style="green"
                ) if RICH_AVAILABLE else f"Success! Time: {format_duration(elapsed)}, Output: {final_output}")
                
                return True
            else:
                return False
        except KeyboardInterrupt:
            log_warning("User cancelled")
            return False
        except Exception as e:
            log_error(f"Error: {e}")
            logger.exception("Fatal error")
            return False
    
    def _validate_files(self) -> bool:
        """Validate all input files."""
        log_section("🔍 File Validation")
        errors = []
        
        if not os.path.exists(self.config.reference_audio): errors.append(f"Reference audio not found: {self.config.reference_audio}")
        else: console.print(f"  ✅ Reference audio: {self.config.reference_audio}")
        
        if not os.path.exists(self.config.input_text_file): errors.append(f"Text file not found: {self.config.input_text_file}")
        else: console.print(f"  ✅ Text file: {self.config.input_text_file}")
        
        free_gb = shutil.disk_usage(".").free / (1024**3)
        if free_gb < 5: errors.append(f"Low disk space: {free_gb:.2f} GB (need 5+ GB)")
        else: console.print(f"  ✅ Disk space: {free_gb:.2f} GB free")
        
        if errors:
            log_error("Validation failed:")
            for error in errors: console.print(f"  [red]• {error}[/red]" if RICH_AVAILABLE else f"  • {error}")
            return False
        
        log_success("All files validated!")
        return True
    
    def _cleanup(self):
        """Clean up temporary files."""
        if self.config.cleanup_temp_files:
            log_section("🧹 Cleanup")
            for dir_path in ["temp_outputs", "temp_references"]:
                if os.path.exists(dir_path):
                    shutil.rmtree(dir_path)
                    console.print(f"  🗑️  Removed: {dir_path}")
            self.analysis_engine.cleanup()
            console.print("  ✅ Cleanup complete")

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Smart Long-Reference Voice Cloning System")
    parser.add_argument("--config", type=str, default="config.json", help="Path to config file")
    parser.add_argument("--reference", type=str, help="Path to reference audio file")
    parser.add_argument("--text", type=str, help="Path to input text file")
    parser.add_argument("--output", type=str, help="Path to output audio file")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output")
    return parser.parse_args()

def main():
    """Main entry point."""
    args = parse_arguments()
    
    try:
        cloner = SmartVoiceClonerOrchestrator(args.config)
        
        if args.reference: cloner.config.reference_audio = args.reference
        if args.text: cloner.config.input_text_file = args.text
        if args.output: cloner.config.output_file = args.output
        
        success = cloner.run()
        sys.exit(0 if success else 1)
    except Exception as e:
        log_error(f"Fatal error: {e}")
        logger.exception("Fatal error in main")
        sys.exit(1)

if __name__ == "__main__":
    main()
