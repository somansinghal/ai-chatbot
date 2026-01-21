

import os
import signal
import numpy as np
import sounddevice as sd
import whisper
import wavio
import pyttsx3
import threading
import keyboard 
from openai import OpenAI

# ====== API KEYS ======
OPENAI_KEY = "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"
ELEVEN_KEY = "sk_ad3f4929db7a4ef45469a073ab89e28ac0006294e1e78439"

# ====== SETTINGS ======
SAMPLE_RATE = 16000
WAKE_WORD = "hey sara"
SILENCE_THRESHOLD = 300
SILENCE_DURATION = 1.2
STOP_FLAG = False  # global flag for stopping with ESC

# ====== ELEVENLABS SETUP ======
try:
    from elevenlabs import ElevenLabs, play
    eleven_available = True
    client_tts = ElevenLabs(api_key=ELEVEN_KEY)
except ImportError:
    eleven_available = False
    client_tts = None
    print("Warning: ElevenLabs module not found. Run: pip install elevenlabs")

# ====== FFMPEG SUPPORT ======
try:
    import imageio_ffmpeg as ffmpeg
    ffmpeg_path = ffmpeg.get_ffmpeg_exe()
    os.environ["PATH"] += os.pathsep + os.path.dirname(ffmpeg_path)
except Exception as e:
    print("FFmpeg warning:", e)

# ====== LOCAL TTS (fallback) ======
engine = pyttsx3.init()
engine.setProperty("rate", 175)

# ====== OPENAI + WHISPER ======
client = OpenAI(api_key=OPENAI_KEY)
print("Loading Whisper model...")
model = whisper.load_model("base")


# ====== HANDLE ESC KEY ======
def esc_listener():
    global STOP_FLAG
    keyboard.wait("esc")
    STOP_FLAG = True
    print("\nESC pressed — Sara stopping...")
    engine.say("Goodbye.")
    engine.runAndWait()
    os._exit(0)


# Start ESC key listener in a separate thread
threading.Thread(target=esc_listener, daemon=True).start()


def speak(text):
    """Speak using ElevenLabs Annie K if available, otherwise local TTS."""
    print(f"Sara: {text}")
    try:
        if client_tts:
            audio = client_tts.text_to_speech.convert(
                voice_id="XW70ikSsadUbinwLMZ5w",  # Annie K voice ID
                model_id="eleven_multilingual_v2",
                text=text
            )
            play(audio)
        else:
            raise Exception("ElevenLabs not initialized.")
    except Exception as e:
        print("ElevenLabs error:", e)
        engine.say(text)
        engine.runAndWait()


def record_until_silence(max_duration=10):
    """Capture audio until silence is detected or ESC is pressed."""
    global STOP_FLAG
    audio_data = []
    silent_chunks = 0
    chunk_size = 1024
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16") as stream:
        while True:
            if STOP_FLAG:
                return np.zeros((1,))
            data, _ = stream.read(chunk_size)
            volume = np.abs(data).mean()
            audio_data.append(data)
            silent_chunks = silent_chunks + 1 if volume < SILENCE_THRESHOLD else 0
            if silent_chunks > (SILENCE_DURATION * SAMPLE_RATE / chunk_size):
                break
            if len(audio_data) * chunk_size / SAMPLE_RATE > max_duration:
                break
    return np.concatenate(audio_data, axis=0)


def transcribe_audio(audio):
    """Transcribe audio using Whisper."""
    if STOP_FLAG:
        return ""
    wavio.write("input.wav", audio, SAMPLE_RATE, sampwidth=2)
    try:
        result = model.transcribe("input.wav")
        text = result["text"].strip().lower()
        print(f"You said: {text}")
        return text
    except Exception as e:
        print("Transcription error:", e)
        return ""


def ask_openai(prompt):
    """Ask GPT for a natural reply."""
    if STOP_FLAG:
        return ""
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are Sara, a friendly and expressive female assistant."},
                {"role": "user", "content": prompt},
            ],
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print("OpenAI error:", e)
        return "Sorry, I couldn’t connect to OpenAI right now."


def listen_for_wake_word():
    """Wait for 'Hey Sara'."""
    print("Listening for 'Hey Sara'... (Press ESC to stop)")
    while True:
        if STOP_FLAG:
            return
        audio = record_until_silence(max_duration=4)
        text = transcribe_audio(audio)
        if WAKE_WORD in text:
            speak("Yes, I'm listening.")
            return True
        if any(word in text for word in ["goodbye", "exit", "quit"]):
            speak("Goodbye.")
            os._exit(0)


def main():
    speak("Hello, I'm Sara. Say 'Hey Sara' when you need me. Press Escape to stop anytime.")
    while not STOP_FLAG:
        listen_for_wake_word()
        if STOP_FLAG:
            break
        audio = record_until_silence(max_duration=12)
        text = transcribe_audio(audio)
        if not text:
            continue
        if any(word in text for word in ["quit", "exit", "goodbye"]):
            speak("Goodbye.")
            break
        reply = ask_openai(text)
        speak(reply)


if __name__ == "__main__":
    main()
