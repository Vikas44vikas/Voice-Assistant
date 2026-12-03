# Groq Voice & Text Assistant

A Gradio chat app powered by Groq's `openai/gpt-oss-120b` model.

## Features

- Text chat with conversation history
- Microphone recording or audio file upload
- Speech-to-text using Groq Whisper
- Optional spoken assistant responses using gTTS
- Environment-variable configuration for local use and hosting

## 1. Requirements

- Python 3.10+
- A Groq API key from https://console.groq.com/keys

## 2. Install and run

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows
# .venv\\Scripts\\activate

pip install -r requirements.txt
```

Copy `.env.example` to `.env`, then add your Groq API key.

```bash
python app.py
```

Open http://127.0.0.1:7860

## 3. How voice works

1. The browser records audio or accepts an uploaded audio file.
2. Groq's Whisper model transcribes it.
3. The transcript is sent to GPT-OSS 120B with the chat history.
4. If “Speak assistant replies” is enabled, gTTS converts the reply to MP3.

The language of gTTS output is currently set to English (`lang="en"`). Change this in
`app.py` if you want another supported gTTS language. Speech output is provided by
Google Text-to-Speech, not by Groq.

## 4. Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | — | Required API key |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Chat model |
| `GROQ_ASR_MODEL` | `whisper-large-v3-turbo` | Speech recognition model |
| `PORT` | `7860` | Web server port |

Never commit your `.env` file or expose your API key in frontend code.
