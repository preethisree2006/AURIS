import os

# Disable PyTorch compilation on Windows
os.environ["TORCH_COMPILE_DISABLE"] = "1"

import torch
from audioseal import AudioSeal
from functools import lru_cache


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


@lru_cache(maxsize=1)
def load_generator():

    generator = AudioSeal.load_generator(
        "audioseal_wm_16bits"
    )

    generator = generator.to(DEVICE)
    generator.eval()

    return generator


@lru_cache(maxsize=1)
def load_detector():

    detector = AudioSeal.load_detector(
        "audioseal_detector_16bits"
    )

    detector = detector.to(DEVICE)
    detector.eval()

    return detector