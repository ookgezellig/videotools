"""
transcribe_single_video.py - Single Video Transcription Tool
=============================================================

A standalone script to transcribe a single video file using local processing.
This tool extracts audio from a video using FFmpeg, then transcribes it using
OpenAI's Whisper model running locally on your machine.

Key Features:
- Zero cost: All processing happens locally (no API calls)
- Uses FFmpeg for audio extraction (converts to 16kHz MP3 for optimal Whisper input)
- Uses Whisper large-v2 model for high-quality transcription
- Outputs plain text transcript (.txt)

Use Cases:
- Quick transcription of a single video without batch processing
- Testing transcription quality before processing larger batches
- Transcribing videos with non-native speakers (supports language forcing)

Requirements:
- FFmpeg installed and accessible
- Python whisper package (pip install openai-whisper)
- Sufficient disk space for Whisper model (~3GB for large-v2)
- GPU recommended for faster processing (falls back to CPU)

Configuration:
- Modify FFMPEG_PATH to point to your FFmpeg installation
- Set WHISPER_MODEL_PATH for model cache location
- Set INPUT_DIR and OUTPUT_DIR for your video/transcript locations
- Change TEST_VIDEO to specify which video to transcribe
- Set LANG for the spoken language in the video

Author: Olaf Janssen (ookgezellig)
License: CC0 - Public Domain
"""

import subprocess
from pathlib import Path
import whisper
import os

# Paths
FFMPEG_PATH = r"C:\Temp\ffmpeg-8.0.1-essentials_build\bin\ffmpeg.exe"
FFMPEG_DIR = r"C:\Temp\ffmpeg-8.0.1-essentials_build\bin"

# Add FFmpeg to PATH for Whisper
os.environ["PATH"] = FFMPEG_DIR + os.pathsep + os.environ.get("PATH", "")
WHISPER_MODEL_PATH = r"D:\whisper_models"
INPUT_DIR = Path(r"D:\KB-OPEN\github-repos\writing-style-profile-olaf\webm-videos\not-yet-transcribed")
OUTPUT_DIR = Path(r"D:\KB-OPEN\github-repos\writing-style-profile-olaf\webm-videos\not-yet-transcribed\transcripts")

# Test with smallest video
TEST_VIDEO = "Video_of_Using_LOD_to_crowdsource_Dutch_WW2_underground_newspapers_on_Wikipedia,_SWIB2016.webm"
LANG = "en"

# Create output directories
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / "raw").mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / "audio").mkdir(parents=True, exist_ok=True)

def extract_audio(video_path: Path, audio_path: Path) -> bool:
    """Extract audio from video using FFmpeg."""
    print(f"Extracting audio from: {video_path.name}")
    cmd = [
        FFMPEG_PATH,
        "-i", str(video_path),
        "-vn",  # No video
        "-acodec", "libmp3lame",
        "-ab", "192k",
        "-ar", "16000",  # 16kHz for Whisper
        "-y",  # Overwrite
        str(audio_path)
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"  Audio extracted: {audio_path.name}")
            return True
        else:
            print(f"  ERROR: {result.stderr}")
            return False
    except Exception as e:
        print(f"  ERROR: {e}")
        return False

def transcribe_audio_file(audio_path: Path, output_dir: Path, video_name: str, model) -> bool:
    """Transcribe audio using Whisper. Output filename matches video name."""
    print(f"Transcribing: {audio_path.name}")
    print("This may take several minutes...")
    try:
        # Force English for this video (speaker has Dutch accent but speaks English)
        result = model.transcribe(str(audio_path), language=LANG, task="transcribe", fp16=False, verbose=True)

        if result and 'text' in result:
            # Use video name (without .webm) for output files
            base_name = video_name.replace('.webm', '')

            # Save as TXT directly in raw folder
            txt_file = output_dir / "raw" / f"{base_name}.txt"
            with open(txt_file, 'w', encoding='utf-8') as f:
                f.write(result['text'])
            print(f"  Saved TXT: {txt_file.name}")

            return True
        else:
            print(f"  ERROR: No transcription result")
            return False
    except Exception as e:
        print(f"  ERROR: {e}")
        return False

def main():
    print("=" * 60)
    print("SINGLE VIDEO TRANSCRIPTION TEST")
    print("Cost: $0 (local FFmpeg + Whisper)")
    print("=" * 60)

    video_path = INPUT_DIR / TEST_VIDEO
    print(f"\nTest video: {TEST_VIDEO}")
    print(f"Size: {video_path.stat().st_size / (1024*1024):.1f} MB")

    # Load Whisper model
    print(f"\nLoading Whisper model (large-v2)...")
    os.environ["XDG_CACHE_HOME"] = WHISPER_MODEL_PATH
    model = whisper.load_model("large-v2", download_root=WHISPER_MODEL_PATH)
    print("Model loaded!\n")

    # Extract audio - use video name for audio file too
    audio_path = OUTPUT_DIR / "audio" / f"{video_path.stem}.mp3"
    if not extract_audio(video_path, audio_path):
        print("FAILED - audio extraction")
        return

    # Transcribe - pass video name to ensure output matches
    if transcribe_audio_file(audio_path, OUTPUT_DIR, TEST_VIDEO, model):
        print("\n" + "=" * 60)
        print("SUCCESS!")
        print(f"Raw transcript: {OUTPUT_DIR / 'raw' / TEST_VIDEO.replace('.webm', '.txt')}")
        print("=" * 60)
    else:
        print("FAILED - transcription")

if __name__ == "__main__":
    main()
