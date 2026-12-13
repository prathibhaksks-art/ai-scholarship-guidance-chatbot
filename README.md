# ScholarAI — AI Scholarship Guidance Chatbot (Python)

An interactive, stateful **AI Scholarship Guidance Chatbot** built with Python. It combines **TF-IDF semantic matching (`scikit-learn`)**, **natural language profile extraction**, **eligibility scoring**, and **application coaching** (SOP, LOR, Academic CV, Document Checklist, Interviews, Timelines) — with both a **Web Chat UI** and a **CLI mode**.

It runs **100% locally out of the box** with zero external API keys required, and optionally supports **RAG + LLM enhancement** if you set `GEMINI_API_KEY` or `OPENAI_API_KEY`.

## Features

- **Conversational Profile Extraction**: Automatically parses your degree level (`bachelors`, `masters`, `phd`), field (`AI`, `ML`, `Data Science`, `Robotics`, `CS`), origin/nationality, target country, GPA/CGPA/percentage (auto-normalized to 4.0), funding preference, and diversity focus.
- **Hybrid Semantic + Eligibility Ranking**: Combines TF-IDF cosine similarity with structured checks (degree, destination, nationality, GPA guideline, funding type) and explains *why* each scholarship matches or flags caveats.
- **Deep Dives & Side-by-Side Comparisons**: Ask `"Tell me more about Erasmus Mundus"` or `"Compare Chevening and Fulbright"`.
- **Application Coaching**: Ask for guidance on Statement of Purpose (SOP), Letters of Recommendation (LOR), Academic CV, Document Checklist, Interview Prep, 12-Month Timeline, and Scam Prevention.
- **Modern Web UI + CLI**: Served via Python's built-in `http.server` with live profile sync, clickable scholarship cards, suggestion chips, and a searchable scholarship catalog.

## Project Structure

- `app.py` — Threaded HTTP server serving the Web UI and JSON API (`/api/chat`, `/api/profile`, `/api/scholarships`, `/api/reset`, `/api/health`)
- `cli.py` — Terminal interactive chat runner
- `chatbot/nlu.py` — Hybrid TF-IDF + rule-based intent classifier & entity/profile extractor
- `chatbot/recommender.py` — Semantic + eligibility scholarship recommender
- `chatbot/guidance.py` — Coaching topics & optional Gemini/OpenAI RAG responder
- `chatbot/engine.py` — Stateful `ScholarshipChatbot` orchestrator
- `data/scholarships.json` — Curated AI/STEM scholarships (global & India-focused)
- `data/guidance.json` — Application coaching knowledge base
- `static/` — Web UI (`index.html`, `styles.css`, `app.js`)
- `tests/test_chatbot.py` — Unit and HTTP API integration tests

## Quick Start

> **Windows Note:** If `python` triggers a Microsoft Store stub on your machine, invoke your installed Python directly (for example: `"C:\Users\PRATHIBHA K S\AppData\Local\Python\bin\python.exe"`).

### 1. Run the Web UI

```powershell
python app.py
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser (or omit `--no-browser` and it opens automatically).

### 2. Run the Terminal CLI

```powershell
python cli.py
```

### 3. Run the Tests

```powershell
python -m unittest discover -s tests -v
```

### Optional: Enable LLM Enhancement (RAG)

Set either environment variable before launching `app.py` or `cli.py`:

```powershell
$env:GEMINI_API_KEY="your-key-here"
# or
$env:OPENAI_API_KEY="your-key-here"
```
