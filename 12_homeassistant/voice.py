"""Text to speech: give it text, hear it spoken.

ElevenLabs makes very natural, expressive voices. Its "eleven_v3" model also
understands AUDIO TAGS written in square brackets inside the text, e.g.

    [sarcastic] Oh, splendid. [sighs] The kitchen light is on. Again.

The tags are not read out loud: they change HOW the next words are said
(tone, emotion, sighs, laughs, whispers...).

    text  --(ElevenLabs)-->  MP3 file  --(sounddevice)-->  your speakers

Needs an internet connection and an API key in .env:
    ELEVENLABS_API_KEY=...    https://elevenlabs.io/app/settings/api-keys

Usage:
    uv run voice.py
"""

import os

import sounddevice
import soundfile
from dotenv import load_dotenv
from elevenlabs.client import ElevenLabs

load_dotenv()

VOICE_ID = "onwK4e9ZLuTAKqWW03F9"  # "Daniel": a calm British male voice
MODEL = "eleven_v3"  # the model that understands [audio tags]

client = ElevenLabs(api_key=os.environ.get("ELEVENLABS_API_KEY"))


def speak(text):
    """Turn text into speech and play it. Waits until it finishes speaking."""
    # 1. Ask ElevenLabs to turn the text into an MP3, and save it.
    #    The MP3 arrives in small pieces (chunks), so we write them one by one.
    #    Each new message overwrites the last one.
    mp3_path = "last_played.mp3"
    audio = client.text_to_speech.convert(
        voice_id=VOICE_ID,
        model_id=MODEL,
        text=text,
        output_format="mp3_44100_128",
    )
    with open(mp3_path, "wb") as f:
        for chunk in audio:
            f.write(chunk)

    # 2. Read the MP3 into raw sound samples, play them, and wait until done.
    samples, sample_rate = soundfile.read(mp3_path)
    sounddevice.play(samples, sample_rate)
    sounddevice.wait()


if __name__ == "__main__":
    speak(
        "[curious] Good evening. Testing voice parameters for you sir. "
    )
