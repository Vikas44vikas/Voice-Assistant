import os
from dotenv import load_dotenv
load_dotenv(override=True)

import base64
import re
import tempfile
import time
from pathlib import Path

import gradio as gr
from groq import Groq
from gtts import gTTS

try:
    import edge_tts  # natural neural voices, no API key needed
except ImportError:
    edge_tts = None

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
ASR_MODEL = os.getenv("GROQ_ASR_MODEL", "whisper-large-v3-turbo")

SYSTEM_PROMPT = """You are a helpful, clear, conversational AI assistant.
Answer in the language used by the user unless they ask otherwise.
For voice conversations, use natural spoken language and avoid unnecessary formatting."""

SPOKEN_PROMPT = """Your reply will be read aloud. Keep it short (1 to 3 sentences) unless
the user asks for detail. Do not use markdown, tables, emojis or bullet points."""

# "Multilingual" voices can speak many languages, including Hindi.
VOICES = {
    "Ava (female, multilingual)": "en-US-AvaMultilingualNeural",
    "Andrew (male, multilingual)": "en-US-AndrewMultilingualNeural",
    "Emma (female, multilingual)": "en-US-EmmaMultilingualNeural",
    "Brian (male, multilingual)": "en-US-BrianMultilingualNeural",
    "Neerja (female, Indian English)": "en-IN-NeerjaNeural",
    "Prabhat (male, Indian English)": "en-IN-PrabhatNeural",
    "Swara (female, Hindi)": "hi-IN-SwaraNeural",
    "Madhur (male, Hindi)": "hi-IN-MadhurNeural",
}
DEFAULT_VOICE = next(iter(VOICES))

CSS = """
.gradio-container { max-width: 760px !important; margin: 0 auto !important; }
#header {
    padding: 22px 26px; border-radius: 16px;
    background: linear-gradient(120deg, #4f46e5, #7c3aed);
}
#header h1, #header p { color: #ffffff !important; margin: 0; }
#header p { opacity: .9; margin-top: 6px; }
#send-btn { min-height: 52px; }
"""


# Starts every new voice reply. If the browser blocks it, the next tap or key press plays it.
HEAD = """
<script>
new MutationObserver(() => {
  const audio = document.querySelector("audio.voice-reply:not([data-started])");
  if (!audio) return;
  audio.dataset.started = "1";
  audio.play().catch((err) => {
    if (err.name !== "NotAllowedError") return;
    const retry = () => { if (audio.isConnected) audio.play().catch(() => {}); };
    document.addEventListener("pointerdown", retry, { once: true });
    document.addEventListener("keydown", retry, { once: true });
  });
}).observe(document.documentElement, { childList: true, subtree: true });
</script>
"""


def get_client():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise gr.Error("GROQ_API_KEY is missing. Add it to your environment or .env file.")
    return Groq(api_key=api_key)


def transcribe_audio(audio_path):
    if not audio_path:
        return ""
    client = get_client()
    with open(audio_path, "rb") as audio_file:
        result = client.audio.transcriptions.create(
            file=(Path(audio_path).name, audio_file.read()),
            model=ASR_MODEL,
            response_format="text",
        )
    text = result if isinstance(result, str) else getattr(result, "text", str(result))
    return text.strip()


def get_text(content):
    """Gradio 6 returns message content as a list of blocks, older versions as a string."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, dict):
        content = [content]
    if isinstance(content, (list, tuple)):
        return "\n".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        ).strip()
    return ""


def clean_for_speech(text):
    """Remove formatting so the voice does not read symbols aloud."""
    text = re.sub(r"```.*?```", " The code is shown on screen. ", text, flags=re.S)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)          # links
    text = re.sub(r"https?://\S+", "", text)                      # bare URLs
    text = re.sub(r"^\s*\|?[\s:|-]+\|[\s:|-]*$", "", text, flags=re.M)  # table rules
    text = re.sub(r"^\s*(#{1,6}|>|[-*+])\s+", "", text, flags=re.M)     # headings, bullets
    text = re.sub(r"[*`~]|__", "", text)
    text = text.replace("|", ", ")
    text = re.sub(r"[\U0001F000-\U0001FAFF☀-➿️]", "", text)  # emojis
    return re.sub(r"[ \t]+", " ", text).strip()


def new_mp3_path():
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as f:
        return f.name


def synthesize(reply, voice_name, speed):
    """Return an mp3 path, or None. A speech failure never loses the text reply."""
    text = clean_for_speech(reply)
    if not text:
        return None
    path = new_mp3_path()

    if edge_tts is not None:
        try:
            voice = VOICES.get(voice_name, VOICES[DEFAULT_VOICE])
            edge_tts.Communicate(text, voice, rate=f"{int(speed):+d}%").save_sync(path)
            return path
        except Exception as exc:
            print(f"edge-tts failed, using gTTS instead: {exc}")

    try:
        lang = "hi" if re.search(r"[ऀ-ॿ]", text) else "en"
        gTTS(text=text, lang=lang).save(path)
        gr.Warning("Using the basic backup voice. Check that edge-tts is installed and up to date.")
        return path
    except Exception as exc:
        os.remove(path)
        gr.Warning(f"The text reply is ready, but speech generation failed: {exc}")
        return None


def audio_player(path):
    """A plain browser audio player that starts as soon as it appears."""
    data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    os.remove(path)
    return (
        "<p>🔊 Assistant voice</p>"
        f"<audio class='voice-reply' controls autoplay style='width:100%' src='data:audio/mpeg;base64,{data}'></audio>"
    )


def answer(message, history, audio_input, voice_reply, voice_name, speed):
    """Yields (chatbot, textbox, microphone, voice player) so the screen updates in stages."""
    history = history or []
    user_text = (message or "").strip()

    if audio_input:
        try:
            transcript = transcribe_audio(audio_input)
        except gr.Error:
            raise
        except Exception as exc:
            raise gr.Error(f"Could not transcribe the audio: {exc}")
        user_text = f"{user_text}\n{transcript}".strip()

    if not user_text:
        raise gr.Error("Type a message or record/upload your voice.")

    system = SYSTEM_PROMPT + ("\n" + SPOKEN_PROMPT if voice_reply else "")
    messages = [{"role": "system", "content": system}]
    for item in history:
        if isinstance(item, dict) and item.get("role") in ("user", "assistant"):
            content = get_text(item.get("content"))
            if content:
                messages.append({"role": item["role"], "content": content})
    messages.append({"role": "user", "content": user_text})

    client = get_client()
    shown = history + [{"role": "user", "content": user_text}]
    yield shown, "", None, None  # show the question immediately

    # GPT-OSS thinks before answering; "low" makes it start sooner.
    extra = {"reasoning_effort": os.getenv("REASONING_EFFORT", "low")} if "gpt-oss" in MODEL else {}
    reply = ""
    started = time.perf_counter()
    try:
        stream = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0.7,
            max_completion_tokens=2048,
            stream=True,
            **extra,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                if not reply:
                    print(f"First words after {time.perf_counter() - started:.1f}s")
                reply += delta
                yield (
                    shown + [{"role": "assistant", "content": reply}],
                    gr.skip(), gr.skip(), gr.skip(),
                )
    except Exception as exc:
        gr.Warning(f"The chat request failed: {exc}")
        yield history, user_text, None, None  # put the question back so it can be resent
        return

    if not reply:
        reply = "I couldn't generate a response."
        yield shown + [{"role": "assistant", "content": reply}], gr.skip(), gr.skip(), gr.skip()

    if voice_reply:
        print(f"Full text after {time.perf_counter() - started:.1f}s")
        voice_started = time.perf_counter()
        audio_path = synthesize(reply, voice_name, speed)
        print(f"Voice created in {time.perf_counter() - voice_started:.1f}s")
        if audio_path:
            yield gr.skip(), gr.skip(), gr.skip(), audio_player(audio_path)


def answer_voice(message, history, audio_input, voice_reply, voice_name, speed):
    """Send audio as soon as it is ready. Ignore the event fired when the box is emptied."""
    if not audio_input:
        yield gr.skip(), gr.skip(), gr.skip(), gr.skip()
        return
    yield from answer(message, history, audio_input, voice_reply, voice_name, speed)


def clear_chat():
    return [], "", None, None


with gr.Blocks(title="Groq Voice & Text Assistant") as demo:
    gr.HTML(
        "<div id='header'><h1>🎙️ Voice Assistant</h1>"
        "<p>Type or talk. Replies appear as they are written and can be read aloud.</p></div>"
    )

    chatbot = gr.Chatbot(
        height=420,
        show_label=False,
        placeholder="### How can I help?\nType a message or tap Record.",
    )
    audio_output = gr.HTML()

    with gr.Row(equal_height=True):
        message = gr.Textbox(
            placeholder="Type your message…",
            show_label=False,
            container=False,
            scale=5,
        )
        send = gr.Button("Send ➤", variant="primary", scale=1, min_width=100, elem_id="send-btn")

    audio_input = gr.Audio(
        sources=["microphone", "upload"],
        type="filepath",
        label="🎤 Speak (sends automatically)",
    )

    with gr.Row():
        stop = gr.Button("⏹ Stop", variant="stop")
        clear = gr.Button("🗑️ New chat")

    with gr.Accordion("⚙️ Settings", open=False):
        voice_reply = gr.Checkbox(value=True, label="Speak assistant replies")
        voice_name = gr.Dropdown(list(VOICES), value=DEFAULT_VOICE, label="Voice")
        speed = gr.Slider(-30, 50, value=0, step=5, label="Speaking speed (%)")
        gr.Markdown(f"Chat: `{MODEL}`  \nSpeech recognition: `{ASR_MODEL}`")

    inputs = [message, chatbot, audio_input, voice_reply, voice_name, speed]
    outputs = [chatbot, message, audio_input, audio_output]
    events = [
        send.click(answer, inputs=inputs, outputs=outputs),
        message.submit(answer, inputs=inputs, outputs=outputs),
        # "change" fires once the recorded or uploaded file is actually available.
        audio_input.change(answer_voice, inputs=inputs, outputs=outputs),
    ]
    # Stop ends the reply being written and removes the player, which stops the sound.
    stop.click(lambda: "", outputs=audio_output, cancels=events)
    # Clearing also cancels a reply that is still being written.
    clear.click(clear_chat, outputs=outputs, cancels=events)

if __name__ == "__main__":
    demo.queue().launch(
        # Local only on your computer; open to the network on Render (which sets RENDER).
        server_name=os.getenv("HOST", "0.0.0.0" if os.getenv("RENDER") else "127.0.0.1"),
        server_port=int(os.getenv("PORT", "7860")),
        theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="violet"),
        css=CSS,
        head=HEAD,
    )
