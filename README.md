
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

## Module 2 – Audio Acquisition and Preprocessing

### Objective

To implement a standardized audio acquisition and preprocessing pipeline that prepares speech recordings for neural audio processing, watermark embedding and subsequent authentication.

### Implemented Features

- Existing audio file input
- Live microphone recording
- Audio format and duration validation
- Silent audio rejection
- Stereo-to-mono conversion
- Audio resampling to 16 kHz
- Peak amplitude normalization
- PCM 16-bit WAV output
- SHA-256 digital fingerprint generation
- Audio metadata extraction
- Original and processed audio comparison
- Waveform visualization
- Automated batch processing
- Integrated command-line pipeline
- Automated unit and integration testing

### Audio Preprocessing Specifications

| Parameter | Specification |
|---|---|
| Target Sample Rate | 16,000 Hz |
| Audio Channels | Mono |
| Output Format | WAV |
| Audio Encoding | PCM 16-bit |
| Target Peak Amplitude | 0.95 |
| Minimum Duration | 1 Second |
| Maximum Duration | 60 Seconds |
| Maximum Input File Size | 25 MB |
| Metadata Format | JSON |
| Fingerprint Algorithm | SHA-256 |
| Visualization Format | PNG |

### Technologies Used

Python, PyTorch, TorchAudio, NumPy, SoundFile, SoundDevice, Matplotlib, Hashlib, JSON and Unittest.

TorchAudio is used for resampling instead of Librosa's SOXR backend due to Windows Application Control compatibility restrictions encountered during development.

### Execution Instructions

Process an existing audio file:

`python -m scripts.run_preprocessing data/original/sample_01.wav`

Record and process live speech:

`python -m scripts.run_preprocessing --record --duration 10`

Execute batch preprocessing:

`python -m scripts.batch_preprocessing`

Generate batch metadata:

`python -m scripts.batch_metadata`

Generate batch waveforms:

`python -m scripts.batch_waveforms`

Execute automated tests:

`python -m unittest discover -s tests -p "test_module2.py" -v`

### Generated Outputs

- `data/preprocessed/` – Standardized speech recordings
- `outputs/metadata/` – JSON metadata reports
- `outputs/waveforms/` – Audio waveform comparisons
- `outputs/reports/` – Local testing evidence

### Testing

The automated testing suite contains 16 test cases covering audio validation, resampling, normalization, encoding, duration preservation, fingerprint generation, metadata extraction, waveform visualization, original file protection and complete pipeline integration.

### Data Privacy

Personal audio recordings and generated outputs are excluded from version control. Synthetic audio is used for automated testing.

### Module Outcome

A standardized speech acquisition and preprocessing pipeline designed to prepare audio for subsequent watermarking, neural codec processing, speech authentication and tamper detection.

## Module 3 – Audio Watermarking and Embedding

**Status:** Implementation and initial functional testing completed.

### Objective

Implement an AI-based audio watermarking system using Meta AudioSeal to embed, detect, extract and verify binary watermarks within speech recordings.

### Implemented Features

- AudioSeal generator and detector initialization
- Random 16-bit binary watermark generation
- Audio watermark embedding
- Watermark detection
- Binary message extraction and verification
- Bit Error Rate (BER) calculation
- Signal-to-Noise Ratio (SNR) calculation
- Mean Squared Error (MSE) calculation
- Automated watermarking pipeline
- JSON metadata generation
- Automated testing using pytest

### Technologies Used

- Python 3.11.9
- PyTorch 2.5.1+cpu
- TorchAudio 2.5.1+cpu
- Meta AudioSeal
- Pytest 9.2.0

### Experimental Results

| Metric | Result |
|---|---|
| Watermark length | 16 bits |
| Embedded message | 1001000011110110 |
| Extracted message | 1001000011110110 |
| Watermark detection | Successful |
| Message recovery accuracy | 100% |
| Bit errors | 0 |
| Bit Error Rate | 0.0 |
| SNR | 26.9894 dB |
| MSE | 0.00002898 |
| Audio duration | 15.8507 seconds |
| Automated tests | 7/7 passed |
| Test execution time | 16.96 seconds |

### Run the Watermarking Pipeline

```bash
python -m scripts.run_watermarking data/preprocessed/sample_01_processed.wav
```

### Run Automated Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests/test_module3.py -v
```

### Current Limitations

The initial evaluation was performed on a single speech recording. Further evaluation across multiple recordings, audio compression and tampering operations is required. Successful watermark recovery alone does not establish complete audio authenticity.

### Outcome

The system successfully embeds and recovers a 16-bit audio watermark in the tested speech recording with zero bit errors. The watermarking pipeline is ready for initial integration with the neural audio codec module.

## Module 4 – Neural Audio Codec Integration

### Objective

Integrate the EnCodec neural audio compression model into the AURIS speech authentication pipeline and evaluate watermark robustness after audio compression and reconstruction.

### Implemented Features

- Pretrained EnCodec 24 kHz model integration
- Audio sample-rate conversion
- Neural audio encoding and token extraction
- Compressed token storage
- Audio decoding and reconstruction
- Multiple compression bitrate configurations
- Post-compression AudioSeal watermark verification
- Bit error rate calculation
- Signal-to-noise ratio and mean squared error evaluation
- Automated JSON report generation
- Unit and integration testing

### Supported Bitrates

1.5, 3, 6, 12 and 24 kbps.

### Execution

`python -m scripts.run_codec data/watermarked/sample_01_processed_watermarked.wav --bandwidth 6`

### Testing

`python -m pytest tests/test_module4.py -v`

### Outputs

- `data/encoded/` – Compressed audio tokens
- `data/reconstructed/` – Reconstructed audio
- `outputs/codec_reports/` – Compression and watermark evaluation reports

### Outcome

The module enables neural audio compression and reconstruction while providing measurable evidence of watermark robustness under different compression conditions.


## Module 5 - Audio Tamper Simulation

### Objective

Evaluate the robustness of embedded AudioSeal
watermarks against different audio modifications.

### Implemented Tampering Techniques

| Technique | Configuration |
|-----------|---------------|
| Noise addition | 20 dB SNR |
| Audio cropping | Remove first 2 seconds |
| Pitch shifting | +2 semitones |
| Speed modification | 1.2x |
| Volume modification | 0.5x amplitude |
| Resampling | 16 kHz to 8 kHz to 16 kHz |
| Silence insertion | 1 second |
| MP3 compression | 64 kbps |
| Audio replacement | Up to 2 seconds |

### Features

- Automated audio tamper simulation
- Preservation of original watermarked audio
- 32-bit floating-point WAV output
- AudioSeal watermark detection
- Watermark message extraction
- Bit Error Rate calculation
- Watermark verification
- Tampering parameter recording
- JSON and CSV evaluation reports
- Graphical robustness comparison
- Automated testing

### Source Files

- src/tamper/attacks.py
- src/tamper/simulator.py
- src/tamper/evaluator.py
- scripts/run_tampering.py
- scripts/plot_tampering.py
- tests/test_module5.py

### Output Directories

- data/tampered/
- outputs/tamper_reports/

### Run Module 5

```powershell
python -m scripts.run_tampering data/watermarked/sample_01_processed_watermarked.wav --message 1001000011110110 --replacement data/original/sample_02.wav
```

### Generate Comparison Graph

```powershell
python -m scripts.plot_tampering
```

### Automated Testing

```powershell
python -m pytest tests/test_module5.py -v
```

Module 5 evaluates watermark robustness.
Watermark presence alone does not establish
that an audio recording is authentic or unmodified.

## Module 6 – Audio Integrity and Fingerprinting

Module 6 implements an additional audio integrity verification layer using cryptographic hashing and acoustic fingerprinting.

### Implemented Features

- SHA-256 audio file hashing
- MFCC and spectral feature extraction
- Global audio fingerprint generation
- Segment-level fingerprint generation
- Cosine similarity comparison
- Audio duration comparison
- Potential tamper segment identification
- HMAC-SHA256 metadata integrity protection
- Batch audio integrity verification
- JSON report generation
- Automated unit and integration testing

### Output

The module generates trusted reference fingerprints and integrity verification reports containing hash verification results, acoustic similarity scores, duration differences and suspicious segment information.

### Limitations

The acoustic similarity thresholds are experimental and require calibration using a larger audio dataset. Fixed-length segment comparisons may become misaligned after cropping, insertion or speed modification. Acoustic similarity alone does not establish audio authenticity.

The reference fingerprint signing key must be securely maintained outside version control.