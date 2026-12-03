import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

print("Default input device:", sd.default.device[0])
print("Recording will last 6 seconds.")

input("Press Enter, then speak...")
audio = sd.rec(
    int(10 * 16000),
    samplerate=16000,
    channels=1,
    dtype="float32"
)

sd.wait()

audio = np.clip(audio, -1.0, 1.0)

print("Peak:", np.max(np.abs(audio)))
print("Average:", np.sqrt(np.mean(audio ** 2)))
print("Samples above 0.99:", np.sum(np.abs(audio) >= 0.99))
print("Total samples:", audio.size)

model = WhisperModel("medium", device="cuda", compute_type="float16")

segments, info = model.transcribe(
    audio[:, 0],
    language="uk",
    beam_size=5,
    initial_prompt="Українська розмовна мова. Можливі нестандартні слова та вирази як 'се'. Не об'єднуй окремі короткі слова."
)

print(f"\nDetected language: {info.language}")
print("Transcription:")
for segment in segments:
    print(segment.text)
