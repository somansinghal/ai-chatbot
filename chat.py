

import os
import warnings
import sounddevice as sd
import soundfile as sf
import pyttsx3
import whisper
from datetime import datetime
import shutil
import time

# --- CLEAN SETUP & WARNINGS ---
warnings.filterwarnings("ignore", message="FP16 is not supported on CPU; using FP32 instead")

# Ensure ffmpeg is available (required by Whisper)
if not shutil.which("ffmpeg"):
    print("⚠️ FFmpeg not found. Please install it via 'brew install ffmpeg' before using the chatbot.")
    exit(1)

# Extend PATH for macOS Homebrew installs
os.environ["PATH"] += os.pathsep + "/opt/homebrew/bin"

# --- INITIALIZE MODELS ---
print("🔊 Initializing speech engine and Whisper model...")
engine = pyttsx3.init()
voices = engine.getProperty('voices')

# --- Optional: choose a clear English voice ---
for v in voices:
    if "english" in v.name.lower():
        engine.setProperty('voice', v.id)
        break

engine.setProperty('rate', 180)  # speaking speed
engine.setProperty('volume', 1.0)  # max volume

model = whisper.load_model("base.en")
samplerate = 16000  # Whisper expects 16kHz input

# --- FUNCTIONS ---

def listen(duration=5):
    """Record audio and transcribe it using Whisper."""
    print("🎤 Listening...")
    try:
        audio = sd.rec(int(duration * samplerate), samplerate=samplerate,
                       channels=1, dtype="float32")
        sd.wait()
        sf.write("temp.wav", audio, samplerate)
    except Exception as e:
        print(f"⚠️ Audio recording error: {e}")
        return ""

    print("🧠 Processing speech...")
    try:
        result = model.transcribe("temp.wav")
        text = result["text"].strip()
        print(f"🗣 You said: {text}")
        return text.lower()
    except Exception as e:
        print(f"⚠️ Whisper error: {e}")
        return ""

def speak(text):
    """Convert text to speech using pyttsx3."""
    if not text:
        return
    print(f"🤖 Speaking: {text}")
    time.sleep(0.3)  # short pause before speaking
    engine.say(text)
    engine.runAndWait()

def generate_response(user_text):
    """Simple rule-based response generator."""
    if not user_text:
        return "Sorry, I didn’t catch that. Could you repeat?"
    if "hello" in user_text:
        return "Hi there! How are you today?"
    elif "time" in user_text:
        return f"The current time is {datetime.now().strftime('%I:%M %p')}."
    elif "your name" in user_text:
        return "I'm Sara, your personal voice assistant."
    elif "bye" in user_text or "exit" in user_text:
        return "Goodbye! Have a great day!"
    else:
        return "I'm still learning. Could you say that another way?"

# --- MAIN LOOP ---
if __name__ == "__main__":
    print("🎧 Voice Assistant Active. Speak after the beep! (Ctrl+C to quit)\n")
    while True:
        user_text = listen()
        response = generate_response(user_text)
        speak(response)
        if "bye" in user_text or "exit" in user_text:
            break

    engine.stop()
    print("👋 Assistant stopped.")

