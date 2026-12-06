from time import perf_counter

from backend.app.core.models import BenchmarkResult
# Ablauf und Zeitmessung für Latency

class CascadeCandidate:
    def __init__(self, stt: STT, translator: Translator, tts: TTS):
        self.stt, self.translator, self.tts = stt, translator, tts

    def run(self, testfall) -> BenchmarkResult:
        t0 = perf_counter()
        transcript = self.stt.transcribe(testfall.audio, testfall.sample_rate, testfall.source_lang)
        t1 = perf_counter()
        translation = self.translator.translate(transcript, testfall.source_lang, testfall.target_lang)
        t2 = perf_counter()
        audio_out = self.tts.synthesize(translation, testfall.target_lang)
        t3 = perf_counter()
        return BenchmarkResult(
            transcript=transcript, translation=translation, audio=audio_out,
            latency={"stt": t1-t0, "translate": t2-t1, "tts": t3-t2, "total": t3-t0},
        )