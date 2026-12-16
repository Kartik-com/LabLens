"""Central configuration for LabLens model backend, parameters, and prompts."""

import os

# ---------------------------------------------------------------------------
# Model & Backend Configuration
# ---------------------------------------------------------------------------
# Supported backends: "llamacpp_server", "ollama", "transformers", "llamacpp"
MODEL_BACKEND: str = os.getenv("LABLENS_BACKEND", "llamacpp_server")

# Official Ollama tag for Google MedGemma 2 E4B (instruction-tuned multimodal).
# Alternative HF model id: "google/medgemma-2-E4B-it"
OLLAMA_MODEL_NAME: str = os.getenv("LABLENS_OLLAMA_MODEL", "medgemma2:e4b")
OLLAMA_BASE_URL: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")

# Local llama.cpp server (OpenAI-compatible multimodal HTTP endpoint)
LLAMACPP_SERVER_URL: str = os.getenv("LABLENS_LLAMA_SERVER_URL", "http://127.0.0.1:8080")
LLAMACPP_MODEL_NAME: str = os.getenv("LABLENS_LLAMA_MODEL", "medgemma-2-E4B-it-UD-IQ3_XXS")

# Hugging Face Transformers fallback configuration
HF_MODEL_ID: str = os.getenv("LABLENS_HF_MODEL", "google/medgemma-2-E4B-it")

# Optional in-process llama-cpp-python GGUF path fallback
LLAMACPP_MODEL_PATH: str = os.getenv("LABLENS_GGUF_PATH", "")

# Inference parameters
EXTRACTION_TEMPERATURE: float = 0.0
SUMMARY_TEMPERATURE: float = 0.2
MODEL_TIMEOUT_SECONDS: int = 240
MAX_EXTRACTION_RETRIES: int = 1
MAX_PDF_PAGES_FOR_VISION: int = 4

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
EXTRACTION_SYSTEM_PROMPT: str = (
    "You are a precise clinical data extraction engine. "
    "Extract laboratory test results from the provided report into strict JSON. "
    "Do NOT interpret results or decide whether values are normal, high, or low. "
    "Return ONLY valid JSON and no markdown fences or commentary."
)

EXTRACTION_USER_PROMPT: str = """Extract every laboratory test result from the report below.

Return ONLY a single JSON object matching this exact schema:
{
  "patient_info_present": <boolean: true if patient name, DOB, MRN, or ID appears, else false>,
  "results": [
    {
      "test_name": <string: name of the lab test>,
      "value": <number (float) or null if non-numeric / unparseable / range-prefixed like "<0.5">,
      "unit": <string: unit of measurement, or "" if missing>,
      "ref_low": <number (float) or null if no lower bound>,
      "ref_high": <number (float) or null if no upper bound>,
      "raw_text": <string: exact snippet or line from the report for this test>
    }
  ]
}

Rules:
1. Do NOT decide or include normal/high/low flags or clinical interpretations.
2. Preserve exact numeric result values as floats (e.g. 242, 14.2, 110). ONLY set "value" to null if the test result value itself starts with a comparator like "<0.5" or ">100" — do NOT confuse a comparator in the Reference Range column (such as "< 200" or ">= 60") with the result value. Always preserve the exact line in "raw_text".
3. For single-sided reference ranges like "< 200" or "Up to 40", set ref_low to null and ref_high to 200 (or 40). For ">= 60" or "> 60", set ref_low to 60 and ref_high to null.
4. If no reference range is listed, set both ref_low and ref_high to null.
5. Output ONLY valid JSON. No extra text.

Report:
"""

EXTRACTION_IMAGE_PROMPT: str = (
    "Read the attached laboratory report image carefully and extract every test result.\n\n"
    + EXTRACTION_USER_PROMPT.replace("\nReport:\n", "")
)

EXTRACTION_RETRY_PROMPT: str = (
    "Your previous response was not valid JSON or did not match the required schema. "
    "Return ONLY a valid JSON object with keys 'patient_info_present' (boolean) and "
    "'results' (list of objects with keys 'test_name', 'value', 'unit', 'ref_low', "
    "'ref_high', 'raw_text'). Do not include any markdown, explanation, or code fences."
)

REQUIRED_DISCLAIMER: str = (
    "This is not a medical diagnosis. Please consult a qualified clinician."
)

SUMMARY_SYSTEM_PROMPT: str = (
    "You are a careful medical communication assistant helping a patient understand "
    "which laboratory values were flagged outside reference ranges. "
    "Write clearly in plain, calm, non-technical language. "
    "Do NOT diagnose any condition, do NOT speculate on causes or diseases, "
    "and do NOT recommend treatments, medications, or lifestyle changes."
)

SUMMARY_USER_PROMPT: str = (
    "Write a concise 3 to 4 line plain-language summary covering ONLY the flagged "
    "out-of-range lab results listed below. Explain simply what each flagged test "
    "measures in general terms and state whether it was above or below the listed "
    "reference range. Do NOT diagnose and do NOT recommend treatment. "
    f'End your response with the exact sentence: "{REQUIRED_DISCLAIMER}"\n\n'
    "Flagged results:\n"
)
