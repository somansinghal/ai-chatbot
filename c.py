import os
import warnings
import sounddevice as sd
import soundfile as sf
import pyttsx3
import whisper
from openai import OpenAI
from gpt4all import GPT4All
import shutil
import time

# --- SETUP ---
warnings.filterwarnings("ignore", message="FP16 is not supported on CPU; using FP32 instead")

# Ensure ffmpeg exists
if not shutil.which("ffmpeg"):
    print("⚠️ FFmpeg not found. Please install it via: brew install ffmpeg")
    exit(1)

# Fix PATH for macOS
os.environ["PATH"] += os.pathsep + "/opt/homebrew/bin"

# --- Initialize Text-to-Speech ---
engine = pyttsx3.init()
engine.setProperty('rate', 175)
engine.setProperty('volume', 1.0)

# Choose English voice (macOS-safe)
for v in engine.getProperty('voices'):
    if "english" in v.name.lower():
        engine.setProperty('voice', v.id)
        break

# --- Initialize Whisper (speech-to-text) ---
print("🎓 Loading Whisper model...")
model = whisper.load_model("base.en")
samplerate = 16000

# --- Initialize AI Models ---
openai_client = OpenAI(api_key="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") 

print("🧠 Loading local GPT4All model (offline backup)...")
try:
    # ✅ Modern working model (small, fast, educational)
    local_model = GPT4All("orca-mini-3b-gguf2-q4_0.gguf")
except Exception as e:
    print(f"⚠️ Could not load GPT4All model: {e}")
    local_model = None

# --- FUNCTIONS ---

def listen(duration=5):
    """Record and transcribe user's voice input."""
    print("🎤 Listening...")
    audio = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=1, dtype="float32")
    sd.wait()
    sf.write("temp.wav", audio, samplerate)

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
    """Speak a given text out loud."""
    if not text:
        return
    print(f"🤖 Speaking: {text}")
    time.sleep(0.3)
    engine.say(text)
    engine.runAndWait()

def get_ai_answer(prompt):
    """Use OpenAI if available, else fall back to GPT4All (offline)."""
    # --- Try OpenAI GPT first ---
    try:
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a friendly educational tutor. Explain clearly and simply."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=250
        )
        answer = response.choices[0].message.content.strip()
        print("🌐 Answer from OpenAI.")
        return answer

    # --- Fallback: GPT4All ---
    except Exception as e:
        print(f"⚠️ Falling back to local GPT4All due to: {e}")
        try:
            if local_model:
                with local_model.chat_session():
                    response = local_model.generate(
                        f"You are an educational assistant. Answer clearly and briefly: {prompt}",
                        max_tokens=250
                    )
                    print("💻 Answer from local GPT4All.")
                    return response.strip()
            else:
                return "Local model not available. Please check your GPT4All setup."
        except Exception as e2:
            print(f"⚠️ Local AI error: {e2}")
            return "Sorry, I couldn’t find an answer right now."

# --- MAIN LOOP ---
if __name__ == "__main__":
    print("\n🎧 Educational Voice Assistant (Hybrid Mode)")
    print("Ask me anything about science, maths, English, or history! (Say 'bye' to quit)\n")

    while True:
        user_text = listen()
        if any(word in user_text for word in ["bye", "exit", "quit"]):
            speak("Goodbye! Keep learning every day!")
            break

        # Generate AI-powered educational answer
        answer = get_ai_answer(user_text)
        speak(answer)

    engine.stop()
    print("👋 Assistant stopped.")
