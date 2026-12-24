import json
import logging
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from app.config import (
    ADAPTER_SOURCE,
    BASE_MODEL_ID,
    HF_ADAPTER_ID,
    HF_TOKEN,
    LOCAL_ADAPTER_DIR,
    MAX_NEW_TOKENS,
    USE_4BIT,
)

logger = logging.getLogger(__name__)


def clean_json_text(text: str) -> str:
    """Strip markdown code fences and isolate the JSON object."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]
    return text.strip()


def parse_json_safely(text: str) -> Optional[Dict[str, Any]]:
    """Parse JSON strictly first, then fall back to json_repair if installed."""
    cleaned = clean_json_text(text)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    try:
        import json_repair

        repaired = json_repair.loads(cleaned)
        if isinstance(repaired, dict):
            return repaired
    except Exception:
        pass

    return None


class ModelService:
    """Thread-safe lazy loader and inference engine for Qwen2.5-1.5B + LoRA adapter."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model = None
        self._tokenizer = None
        self._status: str = "not_loaded"  # not_loaded | loading | ready | error
        self._error: Optional[str] = None
        self._device_info: str = "Not initialized"
        self._adapter_loaded_from: Optional[str] = None
        self._quantization: str = "none"

    def get_status(self) -> Dict[str, Any]:
        return {
            "status": self._status,
            "base_model": BASE_MODEL_ID,
            "hf_adapter_id": HF_ADAPTER_ID,
            "adapter_loaded_from": self._adapter_loaded_from,
            "device": self._device_info,
            "quantization": self._quantization,
            "error": self._error,
        }

    def _resolve_adapter_candidates(self) -> List[str]:
        candidates: List[str] = []
        local_exists = (LOCAL_ADAPTER_DIR / "adapter_config.json").exists()
        if ADAPTER_SOURCE == "local" and local_exists:
            candidates.append(str(LOCAL_ADAPTER_DIR))
            candidates.append(HF_ADAPTER_ID)
        else:
            candidates.append(HF_ADAPTER_ID)
            if local_exists:
                candidates.append(str(LOCAL_ADAPTER_DIR))
        return candidates

    def load_model(self) -> Dict[str, Any]:
        if self._status == "ready" and self._model is not None:
            return self.get_status()

        with self._lock:
            if self._status == "ready" and self._model is not None:
                return self.get_status()

            self._status = "loading"
            self._error = None

            try:
                import torch
                from peft import PeftModel
                from transformers import AutoModelForCausalLM, AutoTokenizer

                has_cuda = torch.cuda.is_available()
                model_kwargs: Dict[str, Any] = {}
                if HF_TOKEN:
                    model_kwargs["token"] = HF_TOKEN

                if has_cuda:
                    gpu_name = torch.cuda.get_device_name(0)
                    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                    self._device_info = f"CUDA ({gpu_name}, {vram_gb:.1f} GB)"

                    use_bnb_4bit = False
                    if USE_4BIT:
                        try:
                            import bitsandbytes  # noqa: F401
                            from transformers import BitsAndBytesConfig

                            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                                load_in_4bit=True,
                                bnb_4bit_quant_type="nf4",
                                bnb_4bit_use_double_quant=True,
                                bnb_4bit_compute_dtype=torch.float16,
                            )
                            model_kwargs["device_map"] = "auto"
                            self._quantization = "4-bit NF4"
                            use_bnb_4bit = True
                        except Exception as bnb_err:
                            logger.warning(
                                "bitsandbytes 4-bit unavailable (%s); falling back to float16.",
                                bnb_err,
                            )

                    if not use_bnb_4bit:
                        model_kwargs["torch_dtype"] = torch.float16
                        model_kwargs["device_map"] = "auto"
                        self._quantization = "fp16"
                else:
                    self._device_info = "CPU"
                    model_kwargs["torch_dtype"] = torch.float32
                    self._quantization = "fp32"

                logger.info("Loading tokenizer & base model: %s", BASE_MODEL_ID)
                tokenizer_kwargs = {"token": HF_TOKEN} if HF_TOKEN else {}
                tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, **tokenizer_kwargs)
                base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, **model_kwargs)

                if not has_cuda:
                    base_model = base_model.to("cpu")

                adapter_loaded = None
                last_adapter_err = None
                for candidate in self._resolve_adapter_candidates():
                    try:
                        logger.info("Loading LoRA adapter from: %s", candidate)
                        peft_kwargs = {}
                        if HF_TOKEN and candidate == HF_ADAPTER_ID:
                            peft_kwargs["token"] = HF_TOKEN
                        model = PeftModel.from_pretrained(base_model, candidate, **peft_kwargs)
                        model.eval()
                        adapter_loaded = candidate
                        break
                    except Exception as exc:
                        logger.warning("Failed to load adapter from %s: %s", candidate, exc)
                        last_adapter_err = exc

                if adapter_loaded is None:
                    raise RuntimeError(f"Could not load LoRA adapter: {last_adapter_err}")

                self._tokenizer = tokenizer
                self._model = model
                self._adapter_loaded_from = adapter_loaded
                self._status = "ready"
                logger.info("Model ready on %s (%s)", self._device_info, self._quantization)
            except Exception as exc:
                self._status = "error"
                self._error = str(exc)
                logger.exception("Model load failed")
                raise

        return self.get_status()

    def generate(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = MAX_NEW_TOKENS,
    ) -> Tuple[str, Dict[str, float]]:
        if self._status != "ready" or self._model is None:
            self.load_model()

        with self._lock:
            import torch

            prompt_text = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            device = next(self._model.parameters()).device
            model_inputs = self._tokenizer([prompt_text], return_tensors="pt").to(device)
            input_len = int(model_inputs.input_ids.shape[1])

            start = time.perf_counter()
            with torch.inference_mode():
                generated_ids = self._model.generate(
                    **model_inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self._tokenizer.eos_token_id,
                )
            elapsed_s = max(time.perf_counter() - start, 1e-6)

            output_ids = generated_ids[0][input_len:]
            output_len = int(output_ids.shape[0])
            response_text = self._tokenizer.decode(output_ids, skip_special_tokens=True).strip()

            metrics = {
                "latency_ms": round(elapsed_s * 1000, 1),
                "input_tokens": input_len,
                "output_tokens": output_len,
                "tokens_per_second": round(output_len / elapsed_s, 2),
            }
            return response_text, metrics


model_service = ModelService()
