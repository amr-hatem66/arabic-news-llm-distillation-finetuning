import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from app.config import BASE_MODEL_ID, HF_ADAPTER_ID, LOCAL_ADAPTER_DIR, LOCUST_REPORT_PATH
from app.model_service import model_service, parse_json_safely
from app.prompts import build_extraction_messages, build_translation_messages
from app.schemas import (
    ExtractRequest,
    InferenceMetrics,
    InferenceResponse,
    TranslateRequest,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"

SAMPLE_ARTICLES: List[Dict[str, str]] = [
    {
        "id": "health-egypt",
        "label": "الصحة — حملة الكشف المبكر",
        "category": "health",
        "story": (
            "أعلنت وزارة الصحة المصرية اليوم إطلاق حملة قومية للكشف المبكر عن أمراض القلب والسكر "
            "في جميع المحافظات، بالتعاون مع منظمة الصحة العالمية. وقال الدكتور خالد عبد الغفار، "
            "نائب رئيس الوزراء للتنمية البشرية ووزير الصحة، خلال مؤتمر صحفي في القاهرة، إن الحملة "
            "تستهدف فحص أكثر من خمسة ملايين مواطن خلال ستة أشهر، وتشمل وحدات متنقلة تصل إلى القرى "
            "الأكثر احتياجاً. وأضاف أن الحملة ستُنفَّذ بالتنسيق مع مستشفى القصر العيني وجامعة عين شمس، "
            "على أن يتم تحويل الحالات التي تحتاج إلى علاج متخصص مجاناً إلى المستشفيات الجامعية."
        ),
    },
    {
        "id": "economy-forbes",
        "label": "الاقتصاد — العائلة والشخصية المالية",
        "category": "economy",
        "story": (
            "ذكرت مجلة فوربس أن العائلة تلعب دوراً محورياً في تشكيل علاقة الأفراد بالمال، حيث تتأثر "
            "هذه العلاقة بأنماط السلوك المالي المتوارثة عبر الأجيال. ويستند التقرير إلى أبحاث الأستاذ "
            "الجامعي شاين إنيت حول الرفاه المالي، والتي توضح أن لكل شخص شخصية مالية تتحدد وفقاً لطريقة "
            "تفاعله مع المال وتجاربه الأسرية في الطفولة. وتنقسم العلاقة بالمال إلى ثلاثة أبعاد رئيسية: "
            "الاكتساب والتركيز على جمع الثروة، والاستخدام كأداة للتمتع بالحياة، والإدارة بوصفها مسؤولية "
            "تتطلب التخطيط المالي الدقيق."
        ),
    },
    {
        "id": "tech-ai",
        "label": "التكنولوجيا — استثمار الذكاء الاصطناعي",
        "category": "technology",
        "story": (
            "أعلنت شركة سدايا للبيانات والذكاء الاصطناعي في الرياض عن إطلاق مبادرة جديدة لتطوير نماذج "
            "لغوية عربية مفتوحة المصدر باستثمارات تبلغ 250 مليون دولار خلال السنوات الثلاث المقبلة. "
            "وأكد المهندس عبد الله الغامدي، رئيس المبادرة، خلال قمة الذكاء الاصطناعي العالمية، أن المشروع "
            "يستهدف تدريب أكثر من 10 آلاف مطور عربي وبناء بنية تحتية سحابية بالتعاون مع جامعة الملك "
            "عبد الله للعلوم والتقنية وشركات تقنية عالمية."
        ),
    },
    {
        "id": "sports-caf",
        "label": "الرياضة — نهائي دوري أبطال أفريقيا",
        "category": "sports",
        "story": (
            "حقق النادي الأهلي المصري فوزاً مهماً على ضيفه الترجي التونسي بهدفين دون رد في المباراة التي "
            "أقيمت مساء السبت على استاد القاهرة الدولي بحضور 60 ألف مشجع. وسجل المهاجم وسام أبو علي "
            "الهدف الأول في الدقيقة 34، قبل أن يضيف حسين الشحات الهدف الثاني في الدقيقة 78، ليقترب "
            "الفريق من التتويج بلقب دوري أبطال أفريقيا للمرة الثانية عشرة في تاريخه."
        ),
    },
]

app = FastAPI(
    title="Arabic News Intelligence API",
    description=(
        "Knowledge-Distilled & LoRA Fine-Tuned Qwen2.5-1.5B-Instruct API for "
        "Arabic News Structured Extraction and Translation."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def serve_ui() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    return {
        "ok": True,
        "model": model_service.get_status(),
    }


@app.post("/api/model/load")
async def load_model() -> Dict[str, Any]:
    try:
        status = await asyncio.to_thread(model_service.load_model)
        return {"ok": True, "model": status}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load model: {exc}")


@app.get("/api/samples")
async def get_samples() -> Dict[str, Any]:
    return {"samples": SAMPLE_ARTICLES}


@app.get("/api/metrics")
async def get_metrics() -> Dict[str, Any]:
    train_results: Dict[str, Any] = {}
    all_results_file = LOCAL_ADAPTER_DIR / "all_results.json"
    if all_results_file.exists():
        try:
            train_results = json.loads(all_results_file.read_text(encoding="utf-8"))
        except Exception:
            train_results = {}

    return {
        "model_info": {
            "base_model": BASE_MODEL_ID,
            "adapter_repo": HF_ADAPTER_ID,
            "hf_url": f"https://huggingface.co/{HF_ADAPTER_ID}",
            "teacher_model": "qwen/qwen3.8-27b (via Groq)",
            "framework": "LLaMA-Factory + PEFT (LoRA)",
            "lora_rank": 64,
            "lora_alpha": 128,
            "target_modules": "All Linear Layers (q, k, v, o, gate, up, down)",
            "train_samples": 2700,
            "epochs": train_results.get("epoch", 3.0),
            "final_train_loss": round(train_results.get("train_loss", 0.1166), 4),
            "final_eval_loss": 0.3579,
            "best_eval_loss": 0.3432,
        },
        "eval_curve": [
            {"step": 100, "epoch": 0.30, "train_loss": 0.4459, "eval_loss": 0.3996},
            {"step": 200, "epoch": 0.59, "train_loss": 0.3983, "eval_loss": 0.3723},
            {"step": 300, "epoch": 0.89, "train_loss": 0.4314, "eval_loss": 0.3557},
            {"step": 400, "epoch": 1.18, "train_loss": 0.2963, "eval_loss": 0.3515},
            {"step": 500, "epoch": 1.48, "train_loss": 0.3177, "eval_loss": 0.3481},
            {"step": 600, "epoch": 1.78, "train_loss": 0.3101, "eval_loss": 0.3432},
            {"step": 700, "epoch": 2.07, "train_loss": 0.1837, "eval_loss": 0.3530},
            {"step": 800, "epoch": 2.37, "train_loss": 0.2041, "eval_loss": 0.3596},
            {"step": 900, "epoch": 2.66, "train_loss": 0.1715, "eval_loss": 0.3571},
            {"step": 1000, "epoch": 2.96, "train_loss": 0.1769, "eval_loss": 0.3581},
            {"step": 1014, "epoch": 3.00, "train_loss": 0.1872, "eval_loss": 0.3579},
        ],
        "load_test": {
            "engine": "vLLM 0.7.2 + Locust",
            "concurrent_users": 20,
            "duration_seconds": 60,
            "total_requests": 37,
            "failure_rate_pct": 0.0,
            "median_latency_ms": 2200,
            "peak_rps": 1.6,
            "throughput_tokens_per_sec": 212.5,
            "report_url": "/assets/locust_results.html" if LOCUST_REPORT_PATH.exists() else None,
        },
        "plots": {
            "training_loss": "/assets/training_loss.png"
            if (LOCAL_ADAPTER_DIR / "training_loss.png").exists()
            else None,
            "eval_loss": "/assets/training_eval_loss.png"
            if (LOCAL_ADAPTER_DIR / "training_eval_loss.png").exists()
            else None,
        },
    }


@app.post("/api/extract", response_model=InferenceResponse)
async def extract_news_details(req: ExtractRequest) -> InferenceResponse:
    messages = build_extraction_messages(req.story)
    try:
        raw_output, metrics = await asyncio.to_thread(
            model_service.generate,
            messages,
            req.max_new_tokens or 1024,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}")

    parsed = parse_json_safely(raw_output)
    return InferenceResponse(
        task="extract",
        data=parsed,
        raw_output=raw_output,
        parsed_successfully=parsed is not None,
        metrics=InferenceMetrics(**metrics),
    )


@app.post("/api/translate", response_model=InferenceResponse)
async def translate_news_story(req: TranslateRequest) -> InferenceResponse:
    messages = build_translation_messages(req.story, req.target_language)
    try:
        raw_output, metrics = await asyncio.to_thread(
            model_service.generate,
            messages,
            req.max_new_tokens or 1024,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}")

    parsed = parse_json_safely(raw_output)
    return InferenceResponse(
        task="translate",
        data=parsed,
        raw_output=raw_output,
        parsed_successfully=parsed is not None,
        metrics=InferenceMetrics(**metrics),
    )


@app.get("/assets/training_loss.png", include_in_schema=False)
async def get_training_loss_plot() -> FileResponse:
    path = LOCAL_ADAPTER_DIR / "training_loss.png"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Training loss plot not found.")
    return FileResponse(path, media_type="image/png")


@app.get("/assets/training_eval_loss.png", include_in_schema=False)
async def get_eval_loss_plot() -> FileResponse:
    path = LOCAL_ADAPTER_DIR / "training_eval_loss.png"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Eval loss plot not found.")
    return FileResponse(path, media_type="image/png")


@app.get("/assets/locust_results.html", include_in_schema=False)
async def get_locust_report() -> FileResponse:
    if not LOCUST_REPORT_PATH.exists():
        raise HTTPException(status_code=404, detail="Locust report not found.")
    return FileResponse(LOCUST_REPORT_PATH, media_type="text/html")
