"""Model client abstraction supporting Ollama, Hugging Face Transformers, and llama.cpp."""

from __future__ import annotations

import base64
from abc import ABC, abstractmethod
from io import BytesIO
from typing import Any

import requests

import config


class ModelClientError(RuntimeError):
    """Raised when the local LLM backend fails or is unreachable."""


class BaseModelClient(ABC):
    """Abstract interface for local vision-language model backends."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        images: list[bytes] | None = None,
        temperature: float = 0.0,
        json_mode: bool = False,
    ) -> str:
        """Generate a text completion given a prompt and optional raw image bytes."""

    def health_check(self) -> tuple[bool, str]:
        """Return `(ok, status_message)` indicating whether the backend is ready."""
        return True, "Ready"


class OllamaClient(BaseModelClient):
    """Local Ollama HTTP API wrapper for MedGemma 2 E4B."""

    def __init__(
        self,
        model_name: str = config.OLLAMA_MODEL_NAME,
        base_url: str = config.OLLAMA_BASE_URL,
        timeout: int = config.MODEL_TIMEOUT_SECONDS,
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def health_check(self) -> tuple[bool, str]:
        """Check that the Ollama daemon is reachable and the target model is pulled."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            resp.raise_for_status()
        except requests.RequestException as exc:
            return (
                False,
                f"Cannot reach Ollama at {self.base_url}: {exc}. "
                "Start Ollama and pull the model with `ollama pull medgemma2:e4b`.",
            )

        models = [m.get("name", "") for m in resp.json().get("models", [])]
        target = self.model_name
        if any(m == target or m.startswith(f"{target}:") or target == m.split(":")[0] for m in models):
            return True, f"Ollama ready ({self.model_name})"
        return (
            False,
            f"Ollama is running, but `{self.model_name}` is not installed. "
            f"Run: `ollama pull {self.model_name}`",
        )

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        images: list[bytes] | None = None,
        temperature: float = 0.0,
        json_mode: bool = False,
    ) -> str:
        """Send a chat completion request to the local Ollama `/api/chat` endpoint."""
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        user_msg: dict[str, Any] = {"role": "user", "content": prompt}
        if images:
            user_msg["images"] = [
                base64.b64encode(img_bytes).decode("ascii") for img_bytes in images
            ]
        messages.append(user_msg)

        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
            },
        }
        if json_mode:
            payload["format"] = "json"

        try:
            resp = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise ModelClientError(
                f"Ollama request failed ({self.base_url}): {exc}"
            ) from exc

        data = resp.json()
        content = data.get("message", {}).get("content", "")
        if not isinstance(content, str) or not content.strip():
            raise ModelClientError("Ollama returned an empty response.")
        return content.strip()


class TransformersClient(BaseModelClient):
    """Hugging Face Transformers fallback for `google/medgemma-2-E4B-it`."""

    def __init__(self, model_id: str = config.HF_MODEL_ID) -> None:
        self.model_id = model_id
        self._processor: Any = None
        self._model: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        try:
            import torch
            from transformers import AutoModelForMultimodalLM, AutoProcessor
        except ImportError as exc:
            raise ModelClientError(
                "Transformers backend requires `transformers` and `torch` installed."
            ) from exc

        self._processor = AutoProcessor.from_pretrained(self.model_id)
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self._model = AutoModelForMultimodalLM.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
            device_map="auto",
        )

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        images: list[bytes] | None = None,
        temperature: float = 0.0,
        json_mode: bool = False,
    ) -> str:
        """Run local inference via Hugging Face Transformers."""
        self._ensure_loaded()
        from PIL import Image

        content_parts: list[dict[str, Any]] = []
        if images:
            for img_bytes in images:
                pil_img = Image.open(BytesIO(img_bytes)).convert("RGB")
                content_parts.append({"type": "image", "image": pil_img})
        content_parts.append({"type": "text", "text": prompt})

        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append(
                {"role": "system", "content": [{"type": "text", "text": system_prompt}]}
            )
        messages.append({"role": "user", "content": content_parts})

        inputs = self._processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self._model.device)

        input_len = inputs["input_ids"].shape[-1]
        do_sample = temperature > 0.0
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": 1536,
            "do_sample": do_sample,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature

        outputs = self._model.generate(**inputs, **gen_kwargs)
        generated_tokens = outputs[0][input_len:]
        return self._processor.decode(generated_tokens, skip_special_tokens=True).strip()


class LlamaCppClient(BaseModelClient):
    """Optional `llama-cpp-python` GGUF wrapper for offline CPU/GPU execution."""

    def __init__(self, model_path: str = config.LLAMACPP_MODEL_PATH) -> None:
        self.model_path = model_path
        self._llm: Any = None

    def _ensure_loaded(self) -> None:
        if self._llm is not None:
            return
        if not self.model_path:
            raise ModelClientError("LLAMACPP_MODEL_PATH is not configured.")
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise ModelClientError(
                "llama.cpp backend requires `llama-cpp-python`."
            ) from exc
        self._llm = Llama(model_path=self.model_path, n_ctx=8192, n_gpu_layers=-1)

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        images: list[bytes] | None = None,
        temperature: float = 0.0,
        json_mode: bool = False,
    ) -> str:
        """Generate text via `llama-cpp-python` chat completion."""
        if images:
            raise ModelClientError(
                "Image input in LlamaCppClient requires Ollama or Transformers multimodal runtime."
            )
        self._ensure_loaded()
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        resp = self._llm.create_chat_completion(
            messages=messages,
            temperature=temperature,
            max_tokens=1536,
        )
        return str(resp["choices"][0]["message"]["content"]).strip()


class LlamaCppServerClient(BaseModelClient):
    """Local `llama.cpp` HTTP server client (OpenAI-compatible + vision support)."""

    def __init__(
        self,
        base_url: str = config.LLAMACPP_SERVER_URL,
        model_name: str = config.LLAMACPP_MODEL_NAME,
        timeout: int = config.MODEL_TIMEOUT_SECONDS,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.timeout = timeout

    def health_check(self) -> tuple[bool, str]:
        """Check that the local llama-server endpoint is reachable and healthy."""
        try:
            resp = requests.get(f"{self.base_url}/health", timeout=5)
            if resp.status_code == 200:
                return True, f"llama.cpp server ready ({self.model_name})"
            return False, f"llama.cpp server status {resp.status_code}: {resp.text[:120]}"
        except requests.RequestException as exc:
            return (
                False,
                f"Cannot reach llama.cpp server at {self.base_url}: {exc}. "
                "Start `llama-server` with the MedGemma 2 E4B GGUF and mmproj files.",
            )

    def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        images: list[bytes] | None = None,
        temperature: float = 0.0,
        json_mode: bool = False,
    ) -> str:
        """Send a chat completion request to local `llama-server` `/v1/chat/completions`."""
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        if images:
            content: Any = [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{base64.b64encode(img).decode('ascii')}"
                    },
                }
                for img in images
            ]
            content.append({"type": "text", "text": prompt})
        else:
            content = prompt

        messages.append({"role": "user", "content": content})

        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": 1536,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        try:
            resp = requests.post(
                f"{self.base_url}/v1/chat/completions",
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise ModelClientError(
                f"llama.cpp server request failed ({self.base_url}): {exc}"
            ) from exc

        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise ModelClientError("llama.cpp server returned no choices.")
        text = choices[0].get("message", {}).get("content", "")
        if not isinstance(text, str) or not text.strip():
            raise ModelClientError("llama.cpp server returned an empty response.")
        return text.strip()


def get_model_client(backend: str | None = None) -> BaseModelClient:
    """Instantiate the configured local model backend."""
    selected = (backend or config.MODEL_BACKEND).strip().lower()
    if selected == "ollama":
        return OllamaClient()
    if selected == "transformers":
        return TransformersClient()
    if selected in ("llamacpp_server", "llama_server"):
        return LlamaCppServerClient()
    if selected in ("llamacpp", "llama.cpp"):
        return LlamaCppClient()
    raise ValueError(f"Unsupported MODEL_BACKEND: {selected!r}")
