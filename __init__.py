# ComfyUI-VoiceSculptor Custom Nodes
# Based on the open-source VoiceSculptor project by ASLP Lab

import os
import sys

# Add current directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

# Import nodes
from .nodes import (
    VoiceSculptorVoiceDesignNode,
    VoiceSculptorVoiceCloneNode,
    VoiceSculptorInstructNode,
)

# Node mappings
NODE_CLASS_MAPPINGS = {
    "FB_VoiceSculptorVoiceDesign": VoiceSculptorVoiceDesignNode,
    "FB_VoiceSculptorVoiceClone": VoiceSculptorVoiceCloneNode,
    "FB_VoiceSculptorInstruct": VoiceSculptorInstructNode,
}

# Node display name mappings
NODE_DISPLAY_NAME_MAPPINGS = {
    "FB_VoiceSculptorVoiceDesign": "🎨 VoiceSculptor VoiceDesign",
    "FB_VoiceSculptorVoiceClone": "🎭 VoiceSculptor VoiceClone",
    "FB_VoiceSculptorInstruct": "📝 VoiceSculptor Instruct TTS",
}

# Version information
__version__ = "1.0.0"

print(f"[VoiceSculptor] ComfyUI-VoiceSculptor v{__version__} loaded")
