import os
from dotenv import load_dotenv
load_dotenv(override=True)

import base64
import re
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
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

SPOKEN_PROMPT = """Your reply will be read aloud. Use natural spoken sentences.
Do not use tables or emojis."""

LENGTH_PROMPTS = {
    "Detailed": """Give a detailed, well-organized answer. Start with a direct answer in one
short sentence, then explain how and why, give examples, and add useful tips or steps.
Use short paragraphs, and headings or lists when they help. If the message is only a
greeting or small talk, reply briefly.""",
    "Short": "Keep the answer short: 1 to 3 sentences, unless the user asks for detail.",
}
DEFAULT_LENGTH = "Detailed"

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

# Speech is made in background threads, so the text keeps streaming meanwhile.
TTS_POOL = ThreadPoolExecutor(max_workers=4)
EDGE_RETRY_AFTER = 300  # seconds to use the backup voice after edge-tts fails
edge_failed_at = None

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


# Plays the voice clips one after another. Removing the clips from the page stops the sound.
# Phones only allow sound after a tap, so the first tap "unlocks" the player.
HEAD = """
<script>
(() => {
  const SILENCE = "data:audio/wav;base64,UklGRigAAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQQAAACAgICA";
  const player = new Audio();
  let replyId = null, queue = [], next = 0, busy = false, unlocked = false;

  const playNext = () => {
    if (busy || next >= queue.length) return;
    busy = true;
    player.src = queue[next++];
    start();
  };

  const start = () => {
    player.play().catch((err) => {
      // Blocked or interrupted: wait, the next tap will start it.
      if (err.name === "AbortError" || err.name === "NotAllowedError") return;
      busy = false;
      playNext();
    });
  };

  const unlock = () => {
    if (busy) { if (player.paused) start(); return; }
    if (unlocked) return;
    player.src = SILENCE;
    player.play().then(() => { unlocked = true; }).catch(() => {});
  };
  ["click", "touchend", "keydown"].forEach(
    (name) => document.addEventListener(name, unlock, true));

  const finished = () => { busy = false; playNext(); };
  player.addEventListener("ended", finished);
  player.addEventListener("error", finished);

  const reset = (id) => {
    player.pause();
    replyId = id; queue = []; next = 0; busy = false;
  };

  new MutationObserver(() => {
    const clips = document.querySelectorAll("span.tts-clip");
    if (!clips.length) { if (replyId !== null) reset(null); return; }
    if (clips[0].dataset.reply !== replyId) reset(clips[0].dataset.reply);
    for (let i = queue.length; i < clips.length; i++) queue.push(clips[i].dataset.src);
    playNext();
  }).observe(document.documentElement, { childList: true, subtree: true });
})();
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


# End of a sentence: punctuation followed by space, CJK punctuation, or a new line.
SENTENCE_END = re.compile(r"[.!?।]+[\"')\]*_]*\s+|[。！？]|\n+")


def split_ready(buffer, first):
    """Return (text ready to speak, text still waiting for more words)."""
    # The first piece is short so speech starts early; later pieces are longer and smoother.
    minimum = 12 if first else 80
    for match in SENTENCE_END.finditer(buffer):
        end = match.end()
        # Never cut inside a code block, and don't send tiny pieces such as "1."
        if end >= minimum and buffer[:end].count("```") % 2 == 0:
            return buffer[:end], buffer[end:]
    # A long opening sentence: start speaking at a comma instead of waiting for the end.
    if first and len(buffer) > 100 and "```" not in buffer:
        match = re.compile(r"[,;:]\s+").search(buffer, 40)
        if match:
            return buffer[:match.end()], buffer[match.end():]
    return "", buffer


def synthesize(text, voice_name, speed):
    """Return (mp3 bytes or None, problem or None). Runs in a background thread."""
    global edge_failed_at
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as f:
        path = f.name
    started = time.perf_counter()
    try:
        edge_ok = edge_failed_at is None or time.monotonic() - edge_failed_at > EDGE_RETRY_AFTER
        if edge_tts is not None and edge_ok:
            try:
                voice = VOICES.get(voice_name, VOICES[DEFAULT_VOICE])
                edge_tts.Communicate(
                    text, voice, rate=f"{int(speed):+d}%",
                    connect_timeout=4, receive_timeout=10,  # give up quickly
                ).save_sync(path)
                edge_failed_at = None
                print(f"edge-tts: {len(text)} characters in {time.perf_counter() - started:.1f}s")
                return Path(path).read_bytes(), None
            except Exception as exc:
                edge_failed_at = time.monotonic()
                print(f"edge-tts failed after {time.perf_counter() - started:.1f}s, using gTTS: {exc!r}")

        lang = "hi" if re.search(r"[ऀ-ॿ]", text) else "en"
        gTTS(text=text, lang=lang, timeout=10).save(path)
        print(f"gTTS: {len(text)} characters, ready after {time.perf_counter() - started:.1f}s")
        return Path(path).read_bytes(), "backup"
    except Exception as exc:
        print(f"Speech generation failed: {exc!r}")
        return None, str(exc)
    finally:
        os.remove(path)


def audio_clips(reply_id, clips):
    """All clips made so far. The script in HEAD plays only the ones it has not queued yet."""
    spans = "".join(
        f"<span class='tts-clip' hidden data-reply='{reply_id}' "
        f"data-src='data:audio/mpeg;base64,{base64.b64encode(clip).decode('ascii')}'></span>"
        for clip in clips
    )
    return f"<p>🔊 Assistant voice (press Stop to silence)</p>{spans}"


def answer(message, history, audio_input, voice_reply, voice_name, speed, length=DEFAULT_LENGTH):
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

    system = SYSTEM_PROMPT + "\n" + LENGTH_PROMPTS.get(length, LENGTH_PROMPTS[DEFAULT_LENGTH])
    if voice_reply:
        system += "\n" + SPOKEN_PROMPT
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

    reply_id = uuid.uuid4().hex
    buffer = ""      # words not yet sent to speech
    jobs = []        # speech jobs, in speaking order
    clips = []       # finished audio, in speaking order
    done = 0         # how many jobs have been collected
    problems = set()

    def speak(piece):
        text = clean_for_speech(piece)
        if re.search(r"\w", text):
            jobs.append(TTS_POOL.submit(synthesize, text, voice_name, speed))

    def collect(wait=False):
        """Take finished jobs in order. Return True if there is new audio."""
        nonlocal done
        added = False
        while done < len(jobs) and (wait or jobs[done].done()):
            data, problem = jobs[done].result()
            done += 1
            if problem:
                problems.add(problem)
            if data:
                if not clips:
                    print(f"First audio after {time.perf_counter() - started:.1f}s")
                clips.append(data)
                added = True
            if wait and added:
                break  # send this clip now, then wait for the next one
        return added

    try:
        stream = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0.7,
            max_completion_tokens=4096,
            stream=True,
            **extra,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                if not reply:
                    print(f"First words after {time.perf_counter() - started:.1f}s")
                reply += delta
                if voice_reply:
                    buffer += delta
                    while True:
                        piece, buffer = split_ready(buffer, first=not jobs)
                        if not piece:
                            break
                        speak(piece)
                player = audio_clips(reply_id, clips) if collect() else gr.skip()
                yield (
                    shown + [{"role": "assistant", "content": reply}],
                    gr.skip(), gr.skip(), player,
                )
    except Exception as exc:
        for job in jobs:
            job.cancel()
        gr.Warning(f"The chat request failed: {exc}")
        yield history, user_text, None, None  # put the question back so it can be resent
        return

    if not reply:
        reply = buffer = "I couldn't generate a response."
        yield shown + [{"role": "assistant", "content": reply}], gr.skip(), gr.skip(), gr.skip()

    if voice_reply:
        print(f"Full text after {time.perf_counter() - started:.1f}s")
        speak(buffer)  # whatever is left after the last full sentence
        try:
            while done < len(jobs):
                if collect(wait=True):
                    yield gr.skip(), gr.skip(), gr.skip(), audio_clips(reply_id, clips)
        finally:
            for job in jobs:  # on Stop, drop speech that has not started yet
                job.cancel()
        if "backup" in problems:
            gr.Warning("Using the basic backup voice. See the terminal for the edge-tts error.")
        if problems - {"backup"}:
            gr.Warning("Some of the reply could not be spoken. See the terminal for details.")


def answer_voice(message, history, audio_input, voice_reply, voice_name, speed, length):
    """Send audio as soon as it is ready. Ignore the event fired when the box is emptied."""
    if not audio_input:
        yield gr.skip(), gr.skip(), gr.skip(), gr.skip()
        return
    yield from answer(message, history, audio_input, voice_reply, voice_name, speed, length)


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
        length = gr.Radio(list(LENGTH_PROMPTS), value=DEFAULT_LENGTH, label="Answer length")
        voice_reply = gr.Checkbox(value=True, label="Speak assistant replies")
        voice_name = gr.Dropdown(list(VOICES), value=DEFAULT_VOICE, label="Voice")
        speed = gr.Slider(-30, 50, value=0, step=5, label="Speaking speed (%)")
        gr.Markdown(f"Chat: `{MODEL}`  \nSpeech recognition: `{ASR_MODEL}`")

    inputs = [message, chatbot, audio_input, voice_reply, voice_name, speed, length]
    outputs = [chatbot, message, audio_input, audio_output]
    events = [
        send.click(answer, inputs=inputs, outputs=outputs),
        message.submit(answer, inputs=inputs, outputs=outputs),
        # "change" fires once the recorded or uploaded file is actually available.
        audio_input.change(answer_voice, inputs=inputs, outputs=outputs),
    ]
    # Stop ends the reply being written and removes the clips, which stops the sound.
    stop.click(lambda: "", outputs=audio_output, cancels=events)
    # Clearing also cancels a reply that is still being written.
    clear.click(clear_chat, outputs=outputs, cancels=events)

if __name__ == "__main__":
    demo.queue().launch(
        # Local only on your computer; open to the network on Render (which sets RENDER).
        server_name=os.getenv("HOST", "0.0.0.0" if os.getenv("RENDER") else "127.0.0.1"),
        server_port=int(os.getenv("PORT", "7860")),
        # Set SHARE=1 to get a temporary public https link for testing on a phone.
        share=os.getenv("SHARE") == "1",
        theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="violet"),
        css=CSS,
        head=HEAD,
    )
