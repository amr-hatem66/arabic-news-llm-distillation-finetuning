# Arabic News Intelligence — Knowledge-Distilled & LoRA Fine-Tuned LLM

An end-to-end **LLM Knowledge Distillation, LoRA Fine-Tuning, Load Testing, and FastAPI Serving** project for Arabic news structured information extraction and translation.

- **Base Student Model:** [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- **Fine-Tuned LoRA Adapter:** [`AmrHatem22/arabic-news-extract-translate-lora`](https://huggingface.co/AmrHatem22/arabic-news-extract-translate-lora)
- **Teacher Model (Distillation):** `qwen/qwen3.8-27b` (via Groq API)
- **Training Framework:** LLaMA-Factory + PEFT (`r=64`, `lora_alpha=128`, all linear layers)

---

## Live UI Preview

### Structured Extraction
![Arabic News Intelligence — Structured Extraction Demo](docs/extraction-demo.png)

### News Translation
![Arabic News Intelligence — News Translation Demo](docs/translation-demo.png)

### Model & Benchmarks Showcase
![Arabic News Intelligence — Model & Benchmarks](docs/benchmarks-demo.jpg)

---

## Key Capabilities

1. **Structured Arabic News Extraction (`/api/extract`)**
   - Extracts an SEO-optimized Arabic title, category (`politics`, `sports`, `art`, `technology`, `economy`, `health`, `entertainment`, `science`), 1–5 summary bullet points, keywords, and typed Named Entities (`person-male`, `person-female`, `organization`, `location`, `event`, `time`, `quantity`, `money`, `product`, `law`, `disease`, `artifact`) in strict Pydantic JSON format.
2. **Structured News Translation (`/api/translate`)**
   - Translates Arabic news articles into English (or other target languages) while preserving journalistic neutrality and returning structured JSON (`translated_title`, `translated_content`).
3. **Interactive Web UI & Benchmark Showcase (`/`)**
   - Served directly from FastAPI with one-click Arabic sample news articles, color-coded entity badges, raw JSON inspection, latency/throughput telemetry, training curves, and Locust load-testing benchmarks.

---

## Architecture Pipeline

```text
Arabic News Corpus
        │
        ▼
[Teacher Model: qwen/qwen3.8-27b via Groq]
  └─ Knowledge Distillation with strict Pydantic JSON Schemas
        │
        ▼
[2,700+ Curated SFT Samples (Extraction + Translation)]
        │
        ▼
[LLaMA-Factory LoRA Fine-Tuning on Qwen2.5-1.5B-Instruct]
  └─ r=64, alpha=128, all linear layers, 3 epochs, cosine LR
        │
        ▼
[Hugging Face Hub Adapter] ──► [FastAPI + PEFT Local App / vLLM + Locust]
```

---

## Training & Load-Testing Benchmarks

| Metric | Result |
| --- | --- |
| Base Model | `Qwen/Qwen2.5-1.5B-Instruct` (1.5B params) |
| LoRA Configuration | `r=64`, `alpha=128`, all linear target modules |
| Training Epochs | `3.0` |
| Final Training Loss | `0.1166` |
| Best Validation Loss | `0.3432` (Final: `0.3579`) |
| vLLM Load Test (Locust) | 20 concurrent users, 60s, **0% failures**, ~212.5 tok/s, 2.2s median latency |

---

## Quick Start (Run Locally)

> **Note:** This project runs **100% locally** on your machine (GPU recommended — tested on **NVIDIA RTX 3050 Ti 4GB VRAM** with 4-bit quantization; automatic CPU fallback is also supported). On the first run, the base model (`Qwen/Qwen2.5-1.5B-Instruct`) and LoRA adapter (`AmrHatem22/arabic-news-extract-translate-lora`) are downloaded once from Hugging Face and cached locally.

### 1. Clone the repository
```bash
git clone https://github.com/amr-hatem66/arabic-news-llm-distillation-finetuning.git
cd arabic-news-llm-distillation-finetuning
```

### 2. Create a virtual environment & install dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# Optional: 4-bit GPU quantization (for 4GB+ VRAM GPUs) & faster Hugging Face downloads
pip install bitsandbytes hf_transfer
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install bitsandbytes hf_transfer
```

### 3. Configure environment (optional)
```powershell
copy .env.example .env   # Windows
# cp .env.example .env   # Linux / macOS
```
*(Optional: add `HF_TOKEN` inside `.env` for faster, rate-limit-free Hugging Face downloads.)*

### 4. Launch the FastAPI server & Web UI
```bash
python run.py
```

Then open in your browser:
- **Interactive Web UI:** `http://127.0.0.1:8000`
- **Swagger API Docs:** `http://127.0.0.1:8000/docs`

Click **Load Model** (or select any Arabic news sample and click **Extract Details** / **Translate Story** to auto-load the model).

---

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Interactive Web UI |
| `GET` | `/api/health` | Server & model load status (device, quantization) |
| `POST` | `/api/model/load` | Explicitly load base model + LoRA adapter into memory |
| `GET` | `/api/samples` | Curated Arabic news samples for quick testing |
| `GET` | `/api/metrics` | Training curves & vLLM/Locust benchmark summary |
| `POST` | `/api/extract` | Run structured extraction on an Arabic news story |
| `POST` | `/api/translate` | Run structured translation on an Arabic news story |

---

## Project Structure

```text
├── app/
│   ├── config.py           # Environment & model configuration
│   ├── schemas.py          # Pydantic schemas (NewsDetails, TranslatedStory, API models)
│   ├── prompts.py          # Exact LLaMA-Factory SFT prompt builders
│   ├── model_service.py    # Lazy-loading Transformers + PEFT inference service
│   ├── main.py             # FastAPI routes & static asset serving
│   └── static/             # Modern HTML/CSS/JS frontend
├── new-finetune-amrr-last/ # Local LoRA adapter weights & training loss plots
├── fine-tuning-lora-using-llama-factory.ipynb
├── locust.py               # Locust load test script
├── locust_results.html     # Locust HTML benchmark report
├── requirements.txt
└── run.py
```
