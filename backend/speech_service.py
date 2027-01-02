
import io

import librosa
from transformers import pipeline


MODEL_ID = "waxal-benchmarking/whisper-small-waxal-amh"

# Load the model only when speech recognition is first requested.
_asr_pipeline = None


def get_asr_pipeline():
    global _asr_pipeline

    if _asr_pipeline is None:
        print("Loading Amharic speech recognition model...")

        _asr_pipeline = pipeline(
            task="automatic-speech-recognition",
            model=MODEL_ID,
            device=-1,  # CPU
        )

        print("Amharic speech recognition model loaded!")

    return _asr_pipeline


def transcribe_audio(audio_bytes: bytes) -> str:
    """
    Convert uploaded audio bytes into Amharic text.
    Audio is converted to mono, 16 kHz before transcription.
    """

    try:
        audio, sample_rate = librosa.load(
            io.BytesIO(audio_bytes),
            sr=16000,
            mono=True,
        )
    except Exception as error:
        raise ValueError(
            f"Could not read the uploaded audio: {error}"
        ) from error

    if len(audio) == 0:
        raise ValueError("The uploaded audio is empty.")

    recognizer = get_asr_pipeline()

    result = recognizer({
        "raw": audio,
        "sampling_rate": 16000,
    })

    return result["text"].strip()
