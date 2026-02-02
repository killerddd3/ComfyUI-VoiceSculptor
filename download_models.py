#!/usr/bin/env python3
"""
Download models for ComfyUI-VoiceSculptor
Requires: pip install huggingface_hub
"""

import os
import shutil
from huggingface_hub import snapshot_download

# Model repositories
VOICE_SCULPTOR_REPO = "ASLP-lab/VoiceSculptor-VD"
XCODEC2_REPO = "HKUSTAudio/xcodec2"

def get_base_path():
    """Get base path for model storage"""
    # Check if running from ComfyUI custom_nodes
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Option 1: ComfyUI/models directory
    try:
        import folder_paths
        comfy_root = os.path.dirname(os.path.abspath(folder_paths.__file__))
        models_dir = os.path.join(comfy_root, "models")
        if os.path.exists(models_dir):
            return models_dir
    except Exception:
        pass
    
    # Option 2: Local models directory
    local_models = os.path.join(current_dir, "models")
    if os.path.exists(local_models) or os.path.basename(current_dir) == "ComfyUI-VoiceSculptor":
        return os.path.join(current_dir, "models")
    
    # Option 3: Parent VoiceSculptor directory
    parent_vs = os.path.join(current_dir, "..", "VoiceSculptor")
    if os.path.exists(parent_vs):
        return parent_vs
    
    # Default: local models
    return os.path.join(current_dir, "models")

def download_model(repo_id: str, subfolder: str, base_path: str):
    """Download a model from HuggingFace"""
    target_dir = os.path.join(base_path, subfolder)
    
    if os.path.exists(target_dir):
        if os.listdir(target_dir):
            print(f"[✓] {subfolder} already exists, skipping...")
            return
    
    print(f"[↓] Downloading {repo_id}...")
    try:
        snapshot_download(
            repo_id=repo_id,
            local_dir=target_dir,
            local_dir_use_symlinks=False
        )
        print(f"[✓] {subfolder} downloaded to {target_dir}")
    except Exception as e:
        print(f"[✗] Failed to download {repo_id}: {e}")
        raise

def main():
    print("=" * 50)
    print("ComfyUI-VoiceSculptor Model Downloader")
    print("=" * 50)
    
    base_path = get_base_path()
    print(f"\nModels will be saved to: {base_path}\n")
    
    # Create directories
    os.makedirs(base_path, exist_ok=True)
    
    # Download VoiceSculptor model
    download_model(VOICE_SCULPTOR_REPO, "voice-sculptor", base_path)
    
    # Download XCodec2 model
    download_model(XCODEC2_REPO, "xcodec2", base_path)
    
    print("\n" + "=" * 50)
    print("Model download complete!")
    print("=" * 50)
    print(f"\nDirectory structure:")
    for item in os.listdir(base_path):
        item_path = os.path.join(base_path, item)
        if os.path.isdir(item_path):
            print(f"  {base_path}/{item}/")

if __name__ == "__main__":
    main()
