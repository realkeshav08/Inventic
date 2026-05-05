"""
book_passage_analyzer.py

Analyze a book passage and report:
  1. Total word count (computed locally)
  2. Predominant emotion
  3. 2-3 possible books the passage might be from (with reasoning)
  4. A 2-3 sentence summary

Primary provider: Google Gemini (free tier via google-generativeai SDK).
Fallback provider: Hugging Face Inference API (free tier).

Usage examples:
    python book_passage_analyzer.py --file sample_passage.txt
    python book_passage_analyzer.py --text "It was the best of times..."
    python book_passage_analyzer.py            # reads stdin until EOF (Ctrl+D / Ctrl+Z)
    python book_passage_analyzer.py --file sample_passage.txt --provider huggingface
"""

import argparse
import json
import os
import re
import sys
from typing import Optional

# python-dotenv lets us pull GEMINI_API_KEY / HUGGINGFACE_API_KEY out of a .env file
# without forcing the user to export environment variables manually.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    # If dotenv is not installed we fall back to plain os.environ. The user will
    # see a clearer error later if their API key is also missing.
    pass


# ---------------------------------------------------------------------------
# Word counting (local, no API)
# ---------------------------------------------------------------------------

def count_words(passage: str) -> int:
    """Return an accurate word count for a passage.

    The regex is designed to handle real-world prose:
      * Contractions like "don't", "it's", "you're" are counted as one word.
      * Hyphenated compounds like "well-known" are counted as one word.
      * Em-dashes (—), en-dashes (–), and double hyphens (--) act as separators.
      * Multiple whitespace, newlines, and surrounding punctuation are ignored.

    Args:
        passage: The raw text to analyze.

    Returns:
        Integer count of words in the passage.
    """
    if not passage or not passage.strip():
        return 0

    # Normalize em/en dashes and double hyphens to spaces so they split words
    # rather than gluing them together (e.g. "light—shone" -> "light shone").
    normalized = re.sub(r"(--|[–—])", " ", passage)

    # A "word" = a run of letters/digits, optionally containing internal
    # apostrophes or single hyphens (for contractions and compound words).
    # Unicode flag ensures accented characters like "café" are matched.
    pattern = r"[A-Za-z0-9À-ɏ]+(?:[''\-][A-Za-z0-9À-ɏ]+)*"
    tokens = re.findall(pattern, normalized, flags=re.UNICODE)
    return len(tokens)


# ---------------------------------------------------------------------------
# Prompt construction (shared between providers)
# ---------------------------------------------------------------------------

# A single, explicit prompt that asks for strict JSON output. We keep this in
# one place so both providers analyze passages with identical instructions.
ANALYSIS_PROMPT_TEMPLATE = """You are a literary analysis assistant.

Analyze the following book passage and respond with ONLY a single JSON object
matching this exact schema (no markdown fences, no prose before or after):

{{
  "predominant_emotion": "string (one word, e.g. joy, sadness, anger, fear, surprise, love, melancholy, hope, despair)",
  "emotion_reasoning": "string (one sentence explaining the emotional cue)",
  "possible_books": [
    {{"title": "string", "author": "string", "reasoning": "string (1-2 sentences citing tone, themes, style)"}},
    {{"title": "string", "author": "string", "reasoning": "string"}}
  ],
  "summary": "string (2-3 sentences summarizing the passage)"
}}

Provide 2 or 3 candidate books. If you genuinely cannot guess, still propose
the closest stylistic matches and say so in the reasoning.

PASSAGE:
\"\"\"
{passage}
\"\"\"
"""


def _build_prompt(passage: str) -> str:
    """Return the analysis prompt with the passage interpolated."""
    return ANALYSIS_PROMPT_TEMPLATE.format(passage=passage)


# ---------------------------------------------------------------------------
# Gemini provider (primary)
# ---------------------------------------------------------------------------

def analyze_with_gemini(passage: str) -> dict:
    """Analyze the passage using Google Gemini's free tier.

    Uses ``response_mime_type="application/json"`` so the model is constrained
    to emit valid JSON. Retries once if the response is not parseable.

    Args:
        passage: The text to analyze.

    Returns:
        A dict with keys: predominant_emotion, emotion_reasoning,
        possible_books (list of {title, author, reasoning}), summary.

    Raises:
        RuntimeError: For missing API key, network/quota errors, or repeated
            JSON parse failures. The message is user-friendly.
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set.\n"
            "  1. Get a free key at https://aistudio.google.com/app/apikey\n"
            "  2. Copy .env.example to .env and paste the key there, OR\n"
            "     export GEMINI_API_KEY=your_key in your shell."
        )

    # Import lazily so that --provider huggingface still works even if the
    # google-generativeai package isn't installed.
    try:
        import google.generativeai as genai
    except ImportError as exc:
        raise RuntimeError(
            "The 'google-generativeai' package is not installed. "
            "Run: pip install -r requirements.txt"
        ) from exc

    genai.configure(api_key=api_key)

    # Try current free-tier-eligible flash models in order. We list a few so
    # the script keeps working as Google rotates the available model names.
    model_names = [
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
    ]
    generation_config = {
        "temperature": 0.3,                       # low = more consistent analysis
        "response_mime_type": "application/json", # forces valid JSON output
    }

    prompt = _build_prompt(passage)
    last_error: Optional[Exception] = None

    for model_name in model_names:
        try:
            model = genai.GenerativeModel(
                model_name=model_name,
                generation_config=generation_config,
            )
        except Exception as exc:
            last_error = exc
            continue

        # Try once, and if JSON parsing fails, retry exactly once before
        # giving up on this model and moving to the next fallback.
        for attempt in range(2):
            try:
                response = model.generate_content(prompt)
            except Exception as exc:
                # Per-model quota errors are common on the free tier (some
                # models advertise limit: 0 for new accounts). Network/auth
                # errors get the same treatment: record and try next model.
                last_error = exc
                break

            text = (response.text or "").strip()
            try:
                return json.loads(text)
            except json.JSONDecodeError as exc:
                last_error = exc
                # On the second failed attempt, fall through to next model.
                continue

    # If every model in the fallback list reported a quota/rate error, give
    # the user actionable guidance instead of a raw stack trace string.
    err_text = str(last_error or "").lower()
    if "quota" in err_text or "rate" in err_text or "429" in err_text:
        raise RuntimeError(
            "Gemini API quota or rate limit hit on every available model. "
            "Wait a minute and retry, check your free-tier usage at "
            "https://aistudio.google.com/, or try --provider huggingface."
        ) from last_error
    raise RuntimeError(
        f"Gemini analysis failed after retries. Last error: {last_error}"
    )


# ---------------------------------------------------------------------------
# Hugging Face provider (fallback)
# ---------------------------------------------------------------------------

def analyze_with_huggingface(passage: str) -> dict:
    """Analyze the passage using the Hugging Face Inference API (free tier).

    HF's hosted text-generation endpoints don't have native JSON-mode, so we
    instruct the model strongly and parse defensively. We use a small,
    instruction-tuned model that is widely hosted on the free Inference API.

    Args:
        passage: The text to analyze.

    Returns:
        Dict with the same shape as ``analyze_with_gemini``.

    Raises:
        RuntimeError: For missing token, network errors, or unparseable output.
    """
    token = os.environ.get("HUGGINGFACE_API_KEY")
    if not token:
        raise RuntimeError(
            "HUGGINGFACE_API_KEY is not set.\n"
            "  1. Get a free token at https://huggingface.co/settings/tokens\n"
            "  2. Add it to your .env file as HUGGINGFACE_API_KEY=..."
        )

    try:
        import requests
import utils.transport
import utils.session
    except ImportError as exc:
        raise RuntimeError(
            "The 'requests' package is not installed. "
            "Run: pip install -r requirements.txt"
        ) from exc

    # Mistral-7B-Instruct is a solid free-tier option on the HF Inference API.
    # Users can swap in any chat-completion model they prefer.
    model_id = "mistralai/Mistral-7B-Instruct-v0.3"
    url = f"https://api-inference.huggingface.co/models/{model_id}"
    headers = {"Authorization": f"Bearer {token}"}

    prompt = _build_prompt(passage)
    payload = {
        "inputs": prompt,
        "parameters": {
            "temperature": 0.3,
            "max_new_tokens": 600,
            "return_full_text": False,
        },
        # Avoid HTTP 503 "model loading" errors on first call.
        "options": {"wait_for_model": True},
    }

    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=60)
    except requests.RequestException as exc:
        raise RuntimeError(f"Hugging Face network error: {exc}") from exc

    if resp.status_code == 401:
        raise RuntimeError("Hugging Face rejected the token (401). Check HUGGINGFACE_API_KEY.")
    if resp.status_code == 429:
        raise RuntimeError("Hugging Face rate limit hit (429). Wait and retry.")
    if not resp.ok:
        raise RuntimeError(f"Hugging Face API error {resp.status_code}: {resp.text[:200]}")

    # The response shape is typically [{"generated_text": "..."}].
    data = resp.json()
    if isinstance(data, list) and data and isinstance(data[0], dict):
        text = data[0].get("generated_text", "")
    elif isinstance(data, dict) and "generated_text" in data:
        text = data["generated_text"]
    else:
        text = json.dumps(data)

    # The model might wrap the JSON in prose or markdown fences — extract
    # the first {...} block before parsing.
    json_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not json_match:
        raise RuntimeError("Hugging Face response did not contain JSON.")
    try:
        return json.loads(json_match.group(0))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Could not parse JSON from HF response: {exc}") from exc


# ---------------------------------------------------------------------------
# Input loaders
# ---------------------------------------------------------------------------

def load_passage_from_file(filepath: str) -> str:
    """Read a UTF-8 text file and return its full contents.

    Args:
        filepath: Path to a .txt file.

    Returns:
        The file's contents as a string.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    with open(filepath, "r", encoding="utf-8") as fh:
        return fh.read()


def load_passage_from_stdin() -> str:
    """Read multi-line input from stdin until EOF.

    On Linux/macOS the user signals EOF with Ctrl+D; on Windows with Ctrl+Z
    followed by Enter. This function blocks until EOF is received.

    Returns:
        The full stdin contents as a single string.
    """
    print(
        "Paste or type your passage. End with Ctrl+D (Linux/macOS) "
        "or Ctrl+Z then Enter (Windows):",
        file=sys.stderr,
    )
    return sys.stdin.read()


# ---------------------------------------------------------------------------
# Output formatting
# ---------------------------------------------------------------------------

def format_output(results: dict) -> str:
    """Format the combined analysis results into a human-readable report.

    Args:
        results: Dict containing keys ``word_count`` plus the LLM analysis
            fields (predominant_emotion, emotion_reasoning, possible_books,
            summary). Missing fields render as "(not provided)".

    Returns:
        A multi-line string ready to print.
    """
    bar = "=" * 60
    lines = [
        bar,
        "  BOOK PASSAGE ANALYSIS",
        bar,
        "",
        f"Word Count: {results.get('word_count', 0)}",
        "",
        f"Predominant Emotion: {results.get('predominant_emotion', '(not provided)')}",
    ]

    reasoning = results.get("emotion_reasoning")
    if reasoning:
        lines.append(f"   - {reasoning}")
    lines.append("")

    lines.append("Possible Books:")
    books = results.get("possible_books") or []
    if not books:
        lines.append("   (none provided)")
    else:
        for idx, book in enumerate(books, 1):
            title = book.get("title", "Unknown")
            author = book.get("author", "Unknown")
            lines.append(f"   {idx}. {title} - {author}")
            book_reason = book.get("reasoning")
            if book_reason:
                lines.append(f"      - {book_reason}")
    lines.append("")

    lines.append("Summary:")
    summary = results.get("summary") or "(not provided)"
    # Indent each summary line for consistent visual alignment.
    for line in summary.splitlines() or [summary]:
        lines.append(f"   {line}")

    lines.append(bar)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def _resolve_passage(args: argparse.Namespace) -> str:
    """Pick the right input source based on CLI flags."""
    if args.file:
        return load_passage_from_file(args.file)
    if args.text is not None:
        return args.text
    return load_passage_from_stdin()


def main() -> int:
    """CLI entry point. Returns a process exit code."""
    parser = argparse.ArgumentParser(
        description="Analyze a book passage: word count, emotion, possible books, summary.",
    )
    # Mutually exclusive input sources keep the CLI unambiguous; if neither
    # flag is given we fall through to stdin.
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--file", help="Path to a .txt file containing the passage.")
    src.add_argument("--text", help="Pass the passage directly as a string.")
    parser.add_argument(
        "--provider",
        choices=["gemini", "huggingface"],
        default="gemini",
        help="Which free LLM provider to use (default: gemini).",
    )
    args = parser.parse_args()

    # 1. Load the passage from whichever source was requested.
    try:
        passage = _resolve_passage(args)
    except FileNotFoundError as exc:
        print(f"Error: file not found: {exc.filename}", file=sys.stderr)
        return 2

    if not passage or not passage.strip():
        print("Error: passage is empty.", file=sys.stderr)
        return 2

    # 2. Local word count (no API).
    word_count = count_words(passage)

    # 3. Warn (but don't fail) on suspiciously short passages — the LLM's
    # book-guessing is unreliable on tiny snippets.
    if word_count < 20:
        print(
            f"Warning: passage is only {word_count} words. "
            "Analysis may be unreliable below ~20 words.",
            file=sys.stderr,
        )

    # 4. LLM analysis via the chosen provider.
    try:
        if args.provider == "gemini":
            analysis = analyze_with_gemini(passage)
        else:
            analysis = analyze_with_huggingface(passage)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    # 5. Combine and print.
    results = {"word_count": word_count, **analysis}
    print(format_output(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
