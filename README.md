# Book Passage Analyzer

A modular Python CLI that analyzes a book passage and reports:

1. **Total word count** (computed locally)
2. **Predominant emotion** (joy, sadness, anger, fear, surprise, love, melancholy, ...)
3. **2–3 possible source books** with brief reasoning
4. **A 2–3 sentence summary**

> **Free APIs only.** This project uses Google Gemini's free tier as the primary
> provider and Hugging Face's free Inference API as an optional fallback. No paid
> services or credit card required.

---

## Setup

### 1. Clone / copy the project

```bash
cd book_passage_analyzer
```

### 2. Create a virtual environment

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Get a free Gemini API key

1. Visit <https://aistudio.google.com/app/apikey>
2. Sign in with a Google account and click **Create API key**
3. Copy the key

### 5. Configure the key

```bash
cp .env.example .env
```

Open `.env` and paste your key:

```
GEMINI_API_KEY=AIza...your_real_key...
```

(Optional) If you also want to use the Hugging Face fallback, get a free token
at <https://huggingface.co/settings/tokens> and add it as
`HUGGINGFACE_API_KEY=...`.

---

## Usage

The script accepts input from a file, a flag, or stdin.

### From a file

```bash
python book_passage_analyzer.py --file sample_passage.txt
```

### From a direct string

```bash
python book_passage_analyzer.py --text "It was the best of times, it was the worst of times..."
```

### From stdin (multi-line)

```bash
python book_passage_analyzer.py
# paste/type your passage, then press Ctrl+D (Linux/macOS) or Ctrl+Z then Enter (Windows)
```

### Choose a provider

```bash
# Default
python book_passage_analyzer.py --file sample_passage.txt --provider gemini

# Fallback
python book_passage_analyzer.py --file sample_passage.txt --provider huggingface
```

---

## Sample output

```
============================================================
  BOOK PASSAGE ANALYSIS
============================================================

Word Count: 247

Predominant Emotion: amusement
   - The passage opens with an ironic, satirical observation about marriage and
     wealth, played for gentle comedy.

Possible Books:
   1. Pride and Prejudice - Jane Austen
      - The exact opening line and the dialogue between Mr. and Mrs. Bennet
        unmistakably identify this novel.
   2. Emma - Jane Austen
      - Same author, same period, same drawing-room comedy of manners and
        marriage politics.

Summary:
   The narrator wryly states that wealthy single men are universally regarded
   as eligible suitors. Mrs. Bennet then excitedly tells her husband that
   Netherfield Park has been let to a rich young man from the north of England.
============================================================
```

---

## Notes on Gemini's free tier

Gemini's free tier (model `gemini-2.0-flash` / `gemini-1.5-flash`) provides
generous request quotas that are more than enough for this assignment. If you
hit a rate limit, wait ~60 seconds and rerun. See
<https://ai.google.dev/pricing> for current limits.

## Project layout

```
book_passage_analyzer/
├── book_passage_analyzer.py    # Main script
├── requirements.txt             # Dependencies
├── .env.example                 # Template for API keys
├── README.md                    # This file
└── sample_passage.txt           # Public-domain passage from Pride and Prejudice
```

## How it works

- `count_words` is a regex-based local counter that handles contractions,
  hyphenated compounds, em-dashes, and Unicode letters correctly.
- `analyze_with_gemini` makes a single Gemini call with
  `response_mime_type="application/json"` and `temperature=0.3`, which forces
  valid structured JSON output.
- `analyze_with_huggingface` is a drop-in fallback that calls the public HF
  Inference API and extracts JSON from the response.
- Both providers share the same prompt (`ANALYSIS_PROMPT_TEMPLATE`) so results
  stay consistent.

## Troubleshooting

- **"GEMINI_API_KEY is not set"** — make sure you copied `.env.example` to `.env`
  and pasted a real key. The script auto-loads `.env` via `python-dotenv`.
- **Quota / 429 errors** — wait a minute. The free tier resets quickly.
- **JSON parse failures** — the script automatically retries once before
  surfacing the error.
