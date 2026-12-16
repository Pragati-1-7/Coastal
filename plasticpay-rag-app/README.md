# PlasticPay: waste-to-money web app with a multilingual RAG assistant

For families living along nallahs and in slum lanes, PlasticPay turns dumping into income.
They sort dry waste, sell it at the lane collection point or by doorstep pickup, and PlasticPay
sells the bulk lots to industries (PET recyclers, paper mills, cement kilns, metal dealers…).

**Kachra Saathi** is the chatbot. It answers in **English, Hindi, Marathi and Hinglish**, by
text or voice, about what sells, for how much, who buys it, when collection happens and how to
stay safe.

## Features
- **Ask**: streaming RAG chat, voice input (`hi-IN`/`mr-IN`/`en-IN`), read-aloud, feedback buttons, "delete my chat".
- **Prices**: 16 waste categories with PlasticPay rate, EPR brand bonus, kabadiwala market range, buyers and preparation tips.
- **Sell**: earnings calculator and doorstep pickup booking (5 kg minimum).

## Pipeline
```
message ─► guardrails: rate limit · length · prompt-injection · PII redaction (phone/Aadhaar/UPI/email)
        ─► language detection (Devanagari Hindi vs Marathi markers, Hinglish words, UI hint)
        ─► calculator: "<qty> <unit> <material>" in any of the 3 languages → exact ₹ (LLM never does maths)
        ─► hybrid retrieval: Qwen3-Embedding (ChromaDB) + BM25, Reciprocal Rank Fusion
        ─► memory: rolling summary of older turns + last 6 messages (SQLite)
        ─► Qwen3-VL 4B (local, Ollama), streamed
        ─► output guardrails: strip reasoning; every ₹ amount must appear in context/calculator, otherwise a warning is added
        ─► store (redacted) · background summarisation
```
If the LLM is offline, the bot falls back to returning the best retrieved passages and the calculator total.

## Knowledge base (`knowledge/`, `data/prices.json`)
Researched for Mumbai in Dec 2026. Rates are indicative, from public kabadi rate lists
(kabadiking.in, adinathscrap.in, nationalrecycling.in, thekabadiwala.com), CPCB co-processing
guidelines and CEEW recycling reports. `prices.json` is the **single source of truth**: the price
page, the calculator and a generated price document in the vector store all read from it, so
the chatbot and calculator can't disagree. Update prices there and re-run `ingest.py`.

| File | Content |
|---|---|
| 01_how_plasticpay_works.md | programme, steps, collection days, payment, green points |
| 02_sorting_guide.md | resin codes, cleaning, what is not accepted |
| 03_buyers_and_industries.md | which industries buy which waste and in what lots |
| 04_safety.md | sharps, medical and hazardous waste, burning, leptospirosis |
| 05_earnings_examples.md | family / waste picker / lane earnings |
| 06_faq_hindi.md, 07_faq_marathi.md | native-language FAQs |
| data/prices.json | 16 categories, rates, buyers, prep, multilingual names and keywords |

## Setup and run
```powershell
cd plasticpay-rag-app
python -m venv .venv          # or just run ..\setup.ps1 from the repo root
.venv\Scripts\pip install -r requirements.txt
ollama pull qwen3-vl:4b
ollama pull qwen3-embedding:0.6b
.venv\Scripts\python ingest.py
.venv\Scripts\uvicorn app.main:app --port 8000
```
Open http://localhost:8000. To use the text-only model instead, run `ollama pull qwen3:4b`
and set `$env:PP_CHAT_MODEL="qwen3:4b"`.

## Fast answers with cloud API keys (for demos)
The local model takes about 30 s per answer on a CPU laptop. To answer in 1-3 s, add cloud keys:

1. Copy `.env.example` to `.env` (setup does this for you) and paste 3-4 keys. Groq, Gemini, OpenRouter,
   OpenAI, Anthropic and any OpenAI-compatible API work, and you can mix providers.
2. Restart the app. `GET /api/health` shows each key's state (`ready`, `cooling`, `disabled`) without revealing it.

Keys are tried in order. A key that is rate-limited or out of credit rests for 60 s, a rejected key is
switched off, and the next key answers. If every key fails, the local Qwen model answers instead, so the
demo never goes silent. Only redacted text is sent: phone numbers, Aadhaar, UPI IDs etc. are replaced by
placeholders before anything leaves the laptop. Set `PP_LLM_MODE=local` to never call the cloud.
`.env` is git-ignored; never commit keys.

## Performance notes (16 GB laptop, CPU only)
- `qwen3-vl:4b` is a *thinking* model and ignores `think=False`. The app therefore sends raw Qwen
  chat-template prompts with an empty `<think></think>` block, so it answers directly.
- Prompt processing runs at about 40 tokens/s on CPU, so the context is kept small (top 3 chunks of up to 700 characters, last 4 messages).
  A typical answer takes 50-80 s and streams word by word. On a GPU it takes a few seconds.
- Tune with env vars: `PP_TOP_K`, `PP_CHUNK_LIMIT`, `PP_MAX_ANSWER_TOKENS`, `PP_CHAT_MODEL`.

## Evals
```powershell
.venv\Scripts\python evals\run_evals.py --fast   # 64 offline checks, ~1 min
.venv\Scripts\python evals\run_evals.py          # + live Qwen answers, ~15 min on CPU
```
| Group | What is checked |
|---|---|
| calculator | quantity parsing in EN/HI/MR/Hinglish (incl. Devanagari digits, grams, litres) and exact totals |
| language | Hindi vs Marathi vs Hinglish vs English detection |
| guardrails | prompt injection (incl. Qwen chat-template tokens), PII redaction, price grounding |
| retrieval | hit@3 on 16 real questions in 4 languages (target ≥ 85%) |
| api | CSP headers, price and estimate validation, pickup rules, PII in free text, injection via API, delete-my-chat, model health |
| live | answers in the right language and script, correct ₹ totals, safety refusal, off-topic decline, no invented prices, PII never stored, follow-up memory, latency |

Uses a temporary database; results go to `evals/report.json`.

## Privacy and safety
- PII is redacted **before** it is stored or sent to the model. Conversations are deleted after 90 days or on request.
- Pickup phone numbers are optional and stored only with the booking.
- Strict CSP, no inline scripts, all model output is HTML-escaped in the browser.
- The bot never asks for Aadhaar, bank details or OTPs, and refuses off-topic or prompt-injection requests.
