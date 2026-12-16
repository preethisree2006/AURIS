
# AURIS 

## An Intelligent Neural Codec-Based Framework for Speech Authentication and Tamper Detection

AURIS (Audio User Recognition and Integrity Security): An Intelligent Neural Codec-Based Framework for Speech Authentication and Tamper Detection

AURIS is a final year project focused on speech authentication, neural audio watermarking, audio reconstruction and tamper detection.

## Technologies

- Python 3.11
- PyTorch
- TorchAudio
- AudioSeal
- EnCodec
- NumPy
- SciPy
- Librosa
- SoundFile
- FFmpeg
- FastAPI
- React (planned)
- Git

## Current Implementation

Module 1: Development Environment and AI Model Setup

- Python virtual environment
- Backend dependencies
- Audio processing libraries
- AudioSeal model testing
- EnCodec model testing
- Combined AI pipeline testing

## Environment Setup

Create a Python 3.11 virtual environment.

Install CPU-based PyTorch:

    python -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu

Install remaining dependencies:

    python -m pip install -r requirements.txt -c constraints.txt

Install FFmpeg separately.

## Run Initial Tests

    python scripts/test_audioseal.py
    python scripts/test_encodec.py
    python scripts/test_audio_pipeline.py

## Development Notes

The current PyTorch version is a temporary compatibility
choice for Windows development.

Initial experiments use synthetic audio. Real speech
authentication and tamper detection require further testing.

## Project Status

Under Development
