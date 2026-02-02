# ComfyUI-Qwen-VoiceSculptor Node Implementation
# Based on the open-source VoiceSculptor project by ASLP Lab

import os
import sys
import torch
import numpy as np
import soundfile as sf
from typing import Dict, Any, List, Optional, Tuple, Union
from pathlib import Path

import folder_paths
from comfy import model_management
from comfy.utils import ProgressBar

# VoiceSculptor uses these special tokens
SPEECH_START = "<|SPEECH_GENERATION_START|>"
SPEECH_END = "<|SPEECH_GENERATION_END|>"
TEXT_UNDERSTANDING_START = "<|TEXT_UNDERSTANDING_START|>"
TEXT_UNDERSTANDING_END = "<|TEXT_UNDERSTANDING_END|>"
PROMPT_END = "<|endofprompt|>"

# Model repository IDs
VOICE_SCULPTOR_MODEL_ID = "ASLP-lab/VoiceSculptor-VD"
XCODEC2_MODEL_ID = "HKUSTAudio/xcodec2"

# Global model cache
_MODEL_CACHE = {}
_MODELS_CHECKED = False


def extract_speech_ids(speech_tokens_str: List[str]) -> List[int]:
    """Extract speech token IDs from token strings like <|s_23456|>"""
    speech_ids = []
    for token_str in speech_tokens_str:
        if token_str.startswith('<|s_') and token_str.endswith('|>'):
            num_str = token_str[4:-2]
            try:
                num = int(num_str)
                speech_ids.append(num)
            except ValueError:
                print(f"[VoiceSculptor] Invalid speech token: {token_str}")
        else:
            print(f"[VoiceSculptor] Unexpected token format: {token_str}")
    return speech_ids


def check_and_download_models():
    """Check and download required models if not present"""
    global _MODELS_CHECKED
    if _MODELS_CHECKED:
        return
    
    # Determine model directory
    current_dir = os.path.dirname(os.path.abspath(__file__))
    try:
        import folder_paths
        comfy_root = os.path.dirname(os.path.abspath(folder_paths.__file__))
        models_dir = os.path.join(comfy_root, "models")
    except Exception:
        models_dir = os.path.join(current_dir, "models")
    
    voice_sculptor_dir = os.path.join(models_dir, "voice-sculptor")
    xcodec2_dir = os.path.join(models_dir, "xcodec2")
    
    os.makedirs(voice_sculptor_dir, exist_ok=True)
    os.makedirs(xcodec2_dir, exist_ok=True)
    
    # Check if models exist
    voice_sculptor_exists = os.path.exists(voice_sculptor_dir) and any(
        os.path.isdir(os.path.join(voice_sculptor_dir, f)) for f in os.listdir(voice_sculptor_dir)
    )
    xcodec2_exists = os.path.exists(xcodec2_dir) and any(
        os.path.isdir(os.path.join(xcodec2_dir, f)) for f in os.listdir(xcodec2_dir)
    )
    
    if not voice_sculptor_exists or not xcodec2_exists:
        print("[VoiceSculptor] Models not found. Please download:")
        print(f"  1. {VOICE_SCULPTOR_MODEL_ID} -> {voice_sculptor_dir}")
        print(f"  2. {XCODEC2_MODEL_ID} -> {xcodec2_dir}")
        print("[VoiceSculptor] Or use the download_models.py script")
    
    _MODELS_CHECKED = True


def find_model_path(base_name: str) -> Optional[str]:
    """Search for model in common locations"""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    search_paths = []
    
    try:
        import folder_paths
        comfy_root = os.path.dirname(os.path.abspath(folder_paths.__file__))
        search_paths.extend([
            os.path.join(comfy_root, "models", "voice-sculptor"),
            os.path.join(comfy_root, "models"),
        ])
    except Exception:
        pass
    
    search_paths.extend([
        os.path.join(current_dir, "models", "voice-sculptor"),
        os.path.join(current_dir, "models"),
        os.path.join(current_dir, "..", "VoiceSculptor"),
    ])
    
    for base_path in search_paths:
        if os.path.exists(base_path):
            for item in os.listdir(base_path):
                item_path = os.path.join(base_path, item)
                if os.path.isdir(item_path):
                    # Check if this is the model directory
                    if base_name.lower() in item.lower() or item.lower() in base_name.lower():
                        return item_path
                    # Check for model files inside
                    if any(f.endswith(('.safetensors', '.bin', '.pt')) for f in os.listdir(item_path)):
                        if base_name.lower() in item.lower():
                            return item_path
    
    return None


def load_models(device: str = "auto") -> Tuple:
    """Load VoiceSculptor and XCodec2 models"""
    global _MODEL_CACHE
    
    cache_key = f"voice_sculptor_{device}"
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]
    
    check_and_download_models()
    
    # Determine device
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    
    print(f"[VoiceSculptor] Loading models on {device}...")
    
    # Find model paths
    voice_sculptor_path = find_model_path("VoiceSculptor-VD")
    xcodec2_path = find_model_path("xcodec2")
    
    if not voice_sculptor_path:
        raise FileNotFoundError(
            "[VoiceSculptor] VoiceSculptor-VD model not found. "
            f"Please place it in models/voice-sculptor/ or download from {VOICE_SCULPTOR_MODEL_ID}"
        )
    
    if not xcodec2_path:
        raise FileNotFoundError(
            "[VoiceSculptor] XCodec2 model not found. "
            f"Please place it in models/xcodec2/ or download from {XCODEC2_MODEL_ID}"
        )
    
    print(f"[VoiceSculptor] Using VoiceSculptor model: {voice_sculptor_path}")
    print(f"[VoiceSculptor] Using XCodec2 model: {xcodec2_path}")
    
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from xcodec2.modeling_xcodec2 import XCodec2Model
        
        # Load VoiceSculptor (LLaSA) model
        tokenizer = AutoTokenizer.from_pretrained(voice_sculptor_path)
        model = AutoModelForCausalLM.from_pretrained(voice_sculptor_path)
        model.eval()
        model.to(device)
        
        # Load XCodec2 model
        codec_model = XCodec2Model.from_pretrained(xcodec2_path)
        codec_model.eval()
        codec_model.to(device)
        
        result = (model, codec_model, tokenizer, device)
        _MODEL_CACHE[cache_key] = result
        
        print(f"[VoiceSculptor] Models loaded successfully")
        return result
        
    except ImportError as e:
        print(f"[VoiceSculptor] Import error: {e}")
        print("[VoiceSculptor] Please install required dependencies: pip install -r requirements.txt")
        raise


def unload_models():
    """Unload all cached models and free memory"""
    global _MODEL_CACHE
    _MODEL_CACHE.clear()
    
    model_management.soft_empty_cache()
    
    import gc
    gc.collect()
    gc.collect()
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    
    print("[VoiceSculptor] Models unloaded, memory cleared")


def normalize_text(text: str) -> str:
    """Normalize Chinese text (basic implementation)"""
    # Basic normalization - can be extended with full text normalization
    return text.strip()


class VoiceSculptorVoiceDesignNode:
    """Voice Design Node - Generate speech from text and voice description"""
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {
                    "multiline": True,
                    "default": "这是一位温柔的女老师，用甜美清脆的嗓音，以适中且自然的语速，娓娓道来一个有趣的童话故事。"
                }),
                "instruct": ("STRING", {
                    "multiline": True,
                    "default": "female, gentle, sweet, story telling",
                    "placeholder": "Voice description (gender, age, tone, style, etc.)"
                }),
                "model_path": (["default", "custom"],),
                "custom_model_path": (["path"], {"default": ""}),
            },
            "optional": {
                "temperature": ("FLOAT", {
                    "default": 0.9,
                    "min": 0.1,
                    "max": 1.0,
                    "step": 0.05
                }),
                "top_p": ("FLOAT", {
                    "default": 0.95,
                    "min": 0.5,
                    "max": 1.0,
                    "step": 0.01
                }),
                "unload_after_generate": ("BOOLEAN", {
                    "default": False,
                    "label_on": "Yes",
                    "label_off": "No"
                }),
            }
        }
    
    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "generate_voice"
    CATEGORY = "audio/voice-sculptor"
    OUTPUT_NODE = True
    
    def __init__(self):
        self.loaded_models = None
    
    def generate_voice(
        self,
        text: str,
        instruct: str,
        model_path: str,
        custom_model_path: str,
        temperature: float = 0.9,
        top_p: float = 0.95,
        unload_after_generate: bool = False
    ):
        try:
            # Load models
            model, codec_model, tokenizer, device = load_models()
            
            # Validate input
            if not text or len(text.strip()) < 5:
                raise ValueError("Input text must be at least 5 characters")
            if len(text) > 500:
                raise ValueError("Input text must be less than 500 characters")
            
            # Normalize inputs
            text = normalize_text(text)
            instruct = normalize_text(instruct)
            
            print(f"[VoiceSculptor] Generating voice for text: {text[:50]}...")
            print(f"[VoiceSculptor] Voice description: {instruct}")
            
            with torch.no_grad():
                # Format input according to VoiceSculptor's expected format
                target_text = instruct + PROMPT_END + text
                formatted_text = f"{TEXT_UNDERSTANDING_START}{target_text}{TEXT_UNDERSTANDING_END}"
                
                chat = [
                    {"role": "user", "content": f"Convert the text to speech: {formatted_text}"},
                    {"role": "assistant", "content": SPEECH_START}
                ]
                
                # Tokenize
                input_ids = tokenizer.apply_chat_template(
                    chat,
                    tokenize=True,
                    return_tensors='pt',
                    continue_final_message=True
                )
                input_ids = input_ids.to(device)
                
                # Get speech end token ID
                speech_end_id = tokenizer.convert_tokens_to_ids(SPEECH_END)
                
                # Generate speech tokens
                outputs = model.generate(
                    input_ids,
                    max_length=2048,
                    eos_token_id=speech_end_id,
                    do_sample=True,
                    top_p=top_p,
                    temperature=temperature,
                )
                
                # Extract generated speech tokens
                generated_ids = outputs[0][input_ids.shape[1]:-1]
                speech_tokens_decoded = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
                
                # Convert token strings to IDs
                speech_token_ids = extract_speech_ids(speech_tokens_decoded)
                
                if not speech_token_ids:
                    raise ValueError("No speech tokens generated")
                
                # Decode speech tokens to waveform
                speech_tokens_tensor = torch.tensor(speech_token_ids).to(device).unsqueeze(0).unsqueeze(0)
                gen_wav = codec_model.decode_code(speech_tokens_tensor)
                
                # Convert to numpy
                wav = gen_wav.squeeze(0).squeeze(0).cpu().numpy()
                sample_rate = 16000
                
                # Ensure correct dtype for ComfyUI
                if wav.dtype != np.float32:
                    wav = wav.astype(np.float32)
            
            # Unload models if requested
            if unload_after_generate:
                unload_models()
            
            # Return in ComfyUI AUDIO format
            return ({
                "waveform": torch.from_numpy(wav).unsqueeze(0),
                "sample_rate": sample_rate,
            },)
            
        except Exception as e:
            print(f"[VoiceSculptor] Error: {e}")
            import traceback
            traceback.print_exc()
            raise



class VoiceSculptorInstructNode:
    """Instruct TTS Node - Text-to-speech with detailed voice instructions"""
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {
                    "multiline": True,
                    "default": "月亮婆婆升上天空啦，星星宝宝都困啦。小白兔躺在床上，盖好小被子，闭上眼睛。"
                }),
                "instruct": ("STRING", {
                    "multiline": True,
                    "default": "female,幼儿园老师,甜美明亮,极慢语速,温柔鼓励,普通话,轻柔适中,咬字清晰",
                    "placeholder": "Voice instructions (comma-separated)"
                }),
            },
            "optional": {
                "temperature": ("FLOAT", {
                    "default": 0.9,
                    "min": 0.1,
                    "max": 1.0,
                    "step": 0.05
                }),
                "top_p": ("FLOAT", {
                    "default": 0.95,
                    "min": 0.5,
                    "max": 1.0,
                    "step": 0.01
                }),
                "top_k": ("INT", {
                    "default": 15,
                    "min": 1,
                    "max": 100,
                    "step": 1
                }),
                "max_tokens": ("INT", {
                    "default": 2048,
                    "min": 256,
                    "max": 4096,
                    "step": 128
                }),
                "unload_after_generate": ("BOOLEAN", {
                    "default": False,
                    "label_on": "Yes",
                    "label_off": "No"
                }),
            }
        }
    
    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "generate_instruct"
    CATEGORY = "audio/voice-sculptor"
    OUTPUT_NODE = True
    
    def __init__(self):
        self.loaded_models = None
    
    def generate_instruct(
        self,
        text: str,
        instruct: str,
        temperature: float = 0.9,
        top_p: float = 0.95,
        top_k: int = 15,
        max_tokens: int = 2048,
        unload_after_generate: bool = False
    ):
        """Instruct TTS with detailed voice control"""
        try:
            # Load models
            model, codec_model, tokenizer, device = load_models()
            
            # Validate input
            if not text or len(text.strip()) < 5:
                raise ValueError("Input text must be at least 5 characters")
            if len(text) > 200:
                raise ValueError("Input text must be less than 200 characters")
            
            # Parse instruct string (comma-separated)
            if isinstance(instruct, str):
                instruct = ",".join([i.strip() for i in instruct.split(",")])
            
            # Normalize inputs
            text = normalize_text(text)
            
            print(f"[VoiceSculptor] Instruct TTS for text: {text[:50]}...")
            print(f"[VoiceSculptor] Instructions: {instruct}")
            
            with torch.no_grad():
                # Format input
                target_text = f"{instruct}{PROMPT_END}{text}"
                formatted_text = f"{TEXT_UNDERSTANDING_START}{target_text}{TEXT_UNDERSTANDING_END}"
                
                chat = [
                    {"role": "user", "content": f"Convert the text to speech: {formatted_text}"},
                    {"role": "assistant", "content": SPEECH_START}
                ]
                
                # Tokenize
                input_ids = tokenizer.apply_chat_template(
                    chat,
                    tokenize=True,
                    return_tensors='pt',
                    continue_final_message=True
                )
                input_ids = input_ids.to(device)
                
                # Get speech end token ID
                speech_end_id = tokenizer.convert_tokens_to_ids(SPEECH_END)
                
                # Generate with sampling params
                outputs = model.generate(
                    input_ids,
                    max_length=max_tokens,
                    eos_token_id=speech_end_id,
                    do_sample=True,
                    top_p=top_p,
                    top_k=top_k,
                    temperature=temperature,
                    repetition_penalty=1.05,
                )
                
                # Extract generated speech tokens
                generated_ids = outputs[0][input_ids.shape[1]:-1]
                speech_tokens_decoded = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
                
                # Convert token strings to IDs
                speech_token_ids = extract_speech_ids(speech_tokens_decoded)
                
                if not speech_token_ids:
                    raise ValueError("No speech tokens generated")
                
                # Decode speech tokens to waveform
                speech_tokens_tensor = torch.tensor(speech_token_ids).to(device).unsqueeze(0).unsqueeze(0)
                gen_wav = codec_model.decode_code(speech_tokens_tensor)
                
                # Convert to numpy
                wav = gen_wav.squeeze(0).squeeze(0).cpu().numpy()
                sample_rate = 16000
                
                # Ensure correct dtype for ComfyUI
                if wav.dtype != np.float32:
                    wav = wav.astype(np.float32)
            
            # Unload models if requested
            if unload_after_generate:
                unload_models()
            
            # Return in ComfyUI AUDIO format
            return ({
                "waveform": torch.from_numpy(wav).unsqueeze(0),
                "sample_rate": sample_rate,
            },)
            
        except Exception as e:
            print(f"[VoiceSculptor] Instruct TTS Error: {e}")
            import traceback
            traceback.print_exc()
            raise
