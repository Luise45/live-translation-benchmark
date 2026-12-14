import os
from pathlib import Path

from google.cloud import speech_v1, texttospeech, translate_v3

# API TEST for Google Cloud Speech-to-Text, Text-to-Speech und Translation Advanced (NMT)
project_id = os.environ["GOOGLE_CLOUD_PROJECT"]
tts = texttospeech.TextToSpeechClient()

# create short german test audio
german_audio = tts.synthesize_speech(
    input=texttospeech.SynthesisInput(text="Hallo, dies ist ein kurzer Test."),
    voice=texttospeech.VoiceSelectionParams(
        language_code="de-DE", name="de-DE-Standard-G"
    ),
    audio_config=texttospeech.AudioConfig(
        audio_encoding=texttospeech.AudioEncoding.LINEAR16,
        sample_rate_hertz=16000,
    ),
).audio_content
Path("test_de.wav").write_bytes(german_audio)

# Text to speech
speech_result = speech_v1.SpeechClient().recognize(
    config=speech_v1.RecognitionConfig(language_code="de-DE", model="default"),
    audio=speech_v1.RecognitionAudio(content=german_audio),
)
german_text = " ".join(
    result.alternatives[0].transcript for result in speech_result.results
)
if not german_text:
    raise RuntimeError("Speech-to-Text hat keinen Text erkannt.")
print("Erkannt:", german_text)

# 3. Translation advanced
parent = f"projects/{project_id}/locations/global"
translation = translate_v3.TranslationServiceClient().translate_text(
    parent=parent,
    contents=[german_text],
    mime_type="text/plain",
    source_language_code="de",
    target_language_code="en",
    model=f"{parent}/models/general/nmt",
)
english_text = translation.translations[0].translated_text
print("Übersetzt:", english_text)

# Save the english audio to a file
english_audio = tts.synthesize_speech(
    input=texttospeech.SynthesisInput(text=english_text),
    voice=texttospeech.VoiceSelectionParams(
        language_code="en-US", name="en-US-Standard-A"
    ),
    audio_config=texttospeech.AudioConfig(
        audio_encoding=texttospeech.AudioEncoding.MP3
    ),
).audio_content
Path("test_en.mp3").write_bytes(english_audio)
print("Fertig: test_en.mp3")
