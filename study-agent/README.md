# AI Study Agent

An intelligent, multi-agent study assistant built with **Python**, **Google Agent Development Kit (ADK)**, **Ollama**, and **Streamlit**.

By default it runs with a local Ollama model, so it does not need a cloud API key. You can still switch to Gemini later if you want.

---

## Features

| Page | What it does |
|------|--------------|
| **Upload PDF** | Validates and extracts text from PDF lecture notes |
| **Generate Summary** | AI-powered structured academic summary |
| **Generate Questions** | 20+ Q&A pairs at easy / medium / hard difficulty levels |
| **Generate Quiz** | Multiple-choice quiz with explanations |
| **Ask Tutor** | Conversational tutor with examples and analogies |
| **Progress Report** | Score history, topic breakdown, and AI evaluation report |

---

## Setup

### 1. Install Ollama

Download and install Ollama from <https://ollama.com/download>.

Then pull the default local model:

```bash
ollama pull llama3.1:8b
```

Keep Ollama running in the background. On most systems it starts automatically.

### 2. Enter the project directory

```bash
cd study-agent
```

### 3. Create and activate a virtual environment

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python -m venv .venv
source .venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure the model

The included `.env` already uses local free mode:

```env
MODEL_PROVIDER=ollama
OLLAMA_MODEL=llama3.1:8b
```

To use another local model, pull it with Ollama and update `OLLAMA_MODEL`, for example:

```bash
ollama pull mistral
```

```env
OLLAMA_MODEL=mistral
```

### 6. Run the app

```bash
streamlit run app.py
```

The app opens at <http://localhost:8501>.

---

## Optional Gemini Mode

If you prefer Google Gemini, edit `.env`:

```env
MODEL_PROVIDER=gemini
GOOGLE_API_KEY=your_google_api_key_here
GEMINI_MODEL=gemini-2.0-flash
```

Then restart Streamlit.

---

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_PROVIDER` | `ollama` | Use `ollama` for local free mode or `gemini` for Google Gemini |
| `OLLAMA_MODEL` | `llama3.1:8b` | Local Ollama model name |
| `GEMINI_MODEL` | `gemini-2.0-flash` | Gemini model name when `MODEL_PROVIDER=gemini` |
| `GOOGLE_API_KEY` | optional | Required only for Gemini AI Studio mode |
| `GOOGLE_GENAI_USE_VERTEXAI` | `False` | Set `True` for Vertex AI |

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `LiteLLM support requires...` | Run `pip install -r requirements.txt` again |
| Ollama connection error | Start Ollama and run `ollama pull llama3.1:8b` |
| Agent returns empty response | Try a smaller PDF excerpt or a stronger local model |
| `No readable text found in PDF` | Use a text-based PDF; scanned image PDFs are not supported |
| Port 8501 in use | Run `streamlit run app.py --server.port 8502` |

---

## License

MIT License - free to use, modify, and distribute.
