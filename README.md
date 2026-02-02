# ComfyUI-VoiceSculptor

ComfyUI custom nodes for VoiceSculptor TTS (LLaSA) by ASLP Lab.

## Features

- **Voice Design**: Generate speech from text with detailed voice descriptions
- **Instruct TTS**: Text-to-speech with granular voice control (gender, age, tone, speed, etc.)
- **Voice Cloning**: Zero-shot voice cloning from reference audio (placeholder)

## Installation

### Prerequisites

1. **ComfyUI** installed
2. **Models downloaded**:
   - [VoiceSculptor-VD](https://huggingface.co/ASLP-lab/VoiceSculptor-VD)
   - [XCodec2](https://huggingface.co/HKUSTAudio/xcodec2)

### Install Node

```bash
# Clone to ComfyUI custom_nodes directory
cd ComfyUI/custom_nodes
git clone https://github.com/flybirdxx/ComfyUI-VoiceSculptor.git

# Install dependencies
cd ComfyUI-VoiceSculptor
pip install -r requirements.txt
```

### Model Setup

Place models in ComfyUI models directory:

```
ComfyUI/
└── models/
    ├── voice-sculptor/      # VoiceSculptor-VD model files
    └── xcodec2/              # XCodec2 model files
```

Or place them alongside the node:

```
ComfyUI/custom_nodes/
└── ComfyUI-VoiceSculptor/
    └── models/
        ├── voice-sculptor/
        └── xcodec2/
```

## Nodes

### VoiceSculptor VoiceDesign

Generate speech using natural language voice descriptions.

**Inputs:**
- `text`: Target text to synthesize
- `instruct`: Voice description (gender, age, tone, style, etc.)
- `temperature`: Sampling temperature (0.1-1.0)
- `top_p`: Top-p sampling parameter (0.5-1.0)
- `unload_after_generate`: Free GPU memory after generation

### VoiceSculptor Instruct TTS

Text-to-speech with detailed voice control parameters.

**Inputs:**
- `text`: Target text
- `instruct`: Voice instructions (comma-separated)
- `temperature`: Sampling temperature
- `top_p`: Top-p sampling
- `top_k`: Top-k sampling
- `max_tokens`: Maximum generation tokens

### VoiceSculptor VoiceClone (BETA)

Zero-shot voice cloning from reference audio.

**Note:** Full voice cloning requires CosyVoice2 library which has complex dependencies. This is a placeholder implementation.

## Usage Example

```
1. Add "VoiceSculptor VoiceDesign" node
2. Enter text: "月亮婆婆升上天空啦，星星宝宝都困啦。"
3. Enter instructions: "female,幼儿园老师,甜美,极慢语速,温柔"
4. Connect audio output to Save Audio node
```

## Voice Design Tips

From [VoiceSculptor Voice Design Guide](VoiceSculptor/docs/voice_design.md):

| Attribute | Example Values |
|-----------|---------------|
| Gender | female, male, neutral |
| Age | child, young, middle-aged, elderly |
| Tone | warm, cold, energetic, calm |
| Speed | slow, fast, moderate |
| Emotion | happy, sad, excited, serious |
| Style | news, story, poetry, conversation |

## Dependencies

| Package | Version | Required |
|---------|---------|----------|
| torch | >=2.0.0 | Yes |
| transformers | >=4.45.0 | Yes |
| numpy | >=1.20.0 | Yes |
| soundfile | Latest | Yes |
| scipy | >=1.11.0 | Yes |

## Troubleshooting

### Model Not Found

```
[VoiceSculptor] Model not found. Please download:
  1. ASLP-lab/VoiceSculptor-VD -> models/voice-sculptor/
  2. HKUSTAudio/xcodec2 -> models/xcodec2/
```

### Import Errors

Ensure dependencies are installed in your ComfyUI Python environment:
```bash
pip install -r requirements.txt
```

## Credit

- **VoiceSculptor**: [ASLP Lab](https://github.com/ASLP-lab/VoiceSculptor)
- **Paper**: [VoiceSculptor: Your Voice, Designed By You](https://arxiv.org/pdf/2601.10629)
- **ComfyUI-Qwen-TTS**: [flybirdxx](https://github.com/flybirdxx/ComfyUI-Qwen-TTS)

## License

Apache-2.0 License (same as original projects)
