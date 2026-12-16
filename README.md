# LabLens

> **Warning:** Demo only. Not for clinical use.

## Overview

**LabLens** is a local laboratory report reader that converts unstructured diagnostic reports (PDF, PNG/JPG images, or pasted text) into structured test tables, deterministically flags values outside their reference ranges, and generates a brief plain-language summary of abnormal findings. Patients and clinical operations teams frequently receive lab results as multi-column PDFs, faxed scans, or raw portal text that are difficult to read and cannot be uploaded to external cloud APIs due to patient privacy rules. LabLens solves this by running the entire extraction and summarization pipeline locally on the user's machine so no protected health information ever leaves the device.

---

## Why MedGemma 2 E4B & Why Local?

- **Medical domain specialization:** Google's **MedGemma 2 E4B** (`google/medgemma-2-E4B-it`) is built on the Gemma 4 multimodal architecture and tuned on medical text and imaging, making it strong at reading lab panel layouts, clinical abbreviations (e.g., `TSH`, `HbA1c`, `eGFR`, `uIU/mL`), and scanned report images directly.
- **Privacy by design:** Diagnostic reports contain sensitive personal and medical data. Running MedGemma 2 E4B locally keeps every file, OCR render, JSON extraction, and summary strictly on `localhost` with zero outbound API calls.
- **Backend choice (`llama.cpp` server + Ollama + Transformers):**
  - The project supports **Ollama** (`medgemma2:e4b`), **llama.cpp server** (`llamacpp_server`), and **Hugging Face Transformers** (`google/medgemma-2-E4B-it`) via a single switch in `config.py` (`MODEL_BACKEND`).
  - Official `medgemma2:e4b` is available in the Ollama library (~6.6 GB) and is ideal on machines with 8+ GB VRAM or 16+ GB RAM.
  - On our test laptop (**7.34 GiB total RAM**, **NVIDIA RTX 3050 4 GB VRAM**), full BF16 Transformers (~16 GB) and Ollama's ~6.6 GB default package exceed available memory. Therefore, our active default backend uses **`llama.cpp` (`llama-server` with Vulkan GPU offload)** running `unsloth/medgemma-2-E4B-it-GGUF` (`medgemma-2-E4B-it-UD-IQ3_XXS.gguf`, 3.76 GB) + `ggml-org/medgemma-2-E4B-it-GGUF` (`mmproj-medgemma-2-E4B-it-Q8_0.gguf`, 0.56 GB) with `-c 4096 -np 1 --reasoning off`. This fits comfortably on 4 GB VRAM + 8 GB RAM without swapping.

---

## Setup Steps

### 1. Create virtual environment and install Python dependencies

```powershell
cd D:\Projects\lablens
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Set up the local model (choose Option A or Option B)

#### Option A: Lightweight `llama.cpp` server (recommended for 4 GB VRAM / 8 GB RAM laptops)

1. Download the `llama.cpp` Windows Vulkan (or CUDA) binary from [ggml-org/llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases) (e.g. `llama-b13360-bin-win-vulkan-x64.zip`) and extract to `D:\llama_cpp`.
2. Download the GGUF weights and multimodal projector to `D:\lablens_models`:
   - [`medgemma-2-E4B-it-UD-IQ3_XXS.gguf`](https://huggingface.co/unsloth/medgemma-2-E4B-it-GGUF) (3.76 GB)
   - [`mmproj-medgemma-2-E4B-it-Q8_0.gguf`](https://huggingface.co/ggml-org/medgemma-2-E4B-it-GGUF) (0.56 GB)
3. Start the local model server:
   ```powershell
   D:\llama_cpp\llama-server.exe `
     -m D:\lablens_models\medgemma-2-E4B-it-UD-IQ3_XXS.gguf `
     --mmproj D:\lablens_models\mmproj-medgemma-2-E4B-it-Q8_0.gguf `
     --host 127.0.0.1 --port 8080 -c 4096 -np 1 -ngl auto --no-mmproj-offload --reasoning off
   ```

#### Option B: Ollama (recommended for 16+ GB RAM or 8+ GB VRAM machines)

1. Install [Ollama](https://ollama.com/download).
2. Pull the official MedGemma 2 E4B model:
   ```powershell
   ollama pull medgemma2:e4b
   ```
3. Switch `MODEL_BACKEND` in `config.py` (or set an environment variable):
   ```powershell
   $env:LABLENS_BACKEND = "ollama"
   ```

### 3. Run LabLens

```powershell
D:\Projects\lablens\.venv\Scripts\streamlit.exe run D:\Projects\lablens\app.py
```

---

## Demo Walkthrough & Screenshot

> **[Screenshot Placeholder: LabLens two-column UI showing uploaded report on the left, color-coded results table (Green=Normal, Red=High, Blue=Low, Grey=Unknown) and plain-language summary on the right]**

1. Open `http://localhost:8501` — note the top **"Demo only. Not for clinical use."** banner and sidebar **"Runs locally. No data is sent to any server."** privacy badge + live model health check.
2. Click **Load sample report** (or upload a PDF/PNG/JPG from `sample_reports/`).
3. Click **Analyze Report**:
   - Text PDFs are extracted via `pdfplumber` / `PyMuPDF`; scanned image-only PDFs automatically render to PNGs for MedGemma vision extraction.
   - Left column displays the original report; right column renders the color-coded table, summary counts, CSV download button, and the 3–4 line summary covering only flagged results.

---

## Sample Reports & Result PDFs (With Real Summaries)

Both the **synthetic input reports** (`sample_reports/`) and the **generated color-coded result PDFs with summaries** (`results/`) are included so you can show real end-to-end runs immediately during an interview:

| Panel | Input Sample File | Generated Result PDF (Table + Summary) | Extraction Mode |
| --- | --- | --- | --- |
| Complete Blood Count (CBC) | [`sample_reports/01_cbc_clean.txt`](sample_reports/01_cbc_clean.txt) | [`results/01_cbc_clean_result.pdf`](results/01_cbc_clean_result.pdf) | Text |
| Thyroid Function Panel | [`sample_reports/04_thyroid_panel.pdf`](sample_reports/04_thyroid_panel.pdf) | [`results/04_thyroid_panel_result.pdf`](results/04_thyroid_panel_result.pdf) | PDF Text (`pdfplumber`) |
| Skewed Fax / Scanned PDF (Hard) | [`sample_reports/09_scanned_skewed_hard.pdf`](sample_reports/09_scanned_skewed_hard.pdf) | [`results/09_scanned_skewed_hard_result.pdf`](results/09_scanned_skewed_hard_result.pdf) | Vision (`PyMuPDF` → PNG → MedGemma) |

### Example 1: `01_cbc_clean.txt` (CBC Panel)

**Extracted & Flagged Table:**

| Test Name | Value | Unit | Reference Range | Flag |
| --- | ---: | --- | --- | --- |
| Hemoglobin | 10.8 | g/dL | 13.5 - 17.5 | **Low** (Blue) |
| WBC Count | 13.4 | 10^3/uL | 4.0 - 11.0 | **High** (Red) |
| Platelets | 245 | 10^3/uL | 150 - 400 | **Normal** (Green) |
| RBC Count | 3.9 | 10^6/uL | 4.5 - 5.9 | **Low** (Blue) |
| MCV | 88.0 | fL | 80.0 - 100.0 | **Normal** (Green) |
| CRP (High-Sens) | `<0.5` | mg/L | 0.0 - 5.0 | **Normal** (Green) |

**Real MedGemma Summary Output:**
> Your hemoglobin level, which measures the amount of oxygen-carrying protein in your blood, was lower than the typical range. Your white blood cell count, which measures the cells that help fight infection, was higher than the typical range. Your red blood cell count, which measures the cells that carry oxygen, was lower than the typical range.
>
> This is not a medical diagnosis. Please consult a qualified clinician.

### Example 2: `04_thyroid_panel.pdf` (Digital PDF)

**Extracted & Flagged Table:**

| Test Name | Value | Unit | Reference Range | Flag |
| --- | ---: | --- | --- | --- |
| TSH | 0.18 | uIU/mL | 0.4 - 4.0 | **Low** (Blue) |
| Free T4 | 2.4 | ng/dL | 0.8 - 1.8 | **High** (Red) |
| Free T3 | 3.5 | pg/mL | 2.3 - 4.2 | **Normal** (Green) |
| Anti-TPO Antibodies | `<9.0` | IU/mL | <= 34 | **Normal** (Green) |

**Real MedGemma Summary Output:**
> Your thyroid-stimulating hormone (TSH) level was lower than the typical range. This test measures how much your brain tells your thyroid gland to produce hormones. Your free T4 level was higher than the typical range. This test measures the amount of the main thyroid hormone in your blood.
>
> This is not a medical diagnosis. Please consult a qualified clinician.

### Example 3: `09_scanned_skewed_hard.pdf` (Image-Only Scanned Fax PDF)

**Extracted & Flagged Table (via MedGemma Vision):**

| Test Name | Value | Unit | Reference Range | Flag |
| --- | ---: | --- | --- | --- |
| TSH | 5.8 | uIU/ml | 0.4 - 4.0 | **High** (Red) |
| Hemoglobin | 11.4 | g/dL | 12.0 - 15.5 | **Low** (Blue) |
| Glucose (Random) | 96.0 | mg/dL | 70 - 140 | **Normal** (Green) |
| Platelet Count | 142.0 | 10^3/uL | 150 - 400 | **Low** (Blue) |

**Real MedGemma Summary Output:**
> Your thyroid-stimulating hormone (TSH) level was higher than the normal range. Your hemoglobin level was lower than the normal range. Your platelet count was also lower than the normal range.
>
> This is not a medical diagnosis. Please consult a qualified clinician.

---

## How to Explain LabLens Simply (Beginner Interview Guide)

If an interviewer asks *"How does it work under the hood?"*, you can explain it in **4 simple steps**:

1. **Everything stays on this laptop (Privacy):** Normally, sending a patient's blood test to ChatGPT or a cloud API sends private health data over the internet. LabLens runs Google's **MedGemma 2 E4B** model directly on your own computer (`127.0.0.1`), so zero data ever leaves the machine.
2. **Smart input reader (`extractor.py`):** Whether the user pastes text, uploads a photo, or uploads a PDF, LabLens prepares it automatically. If a PDF has real text, it reads the text with `pdfplumber`; if it is a scanned photo PDF with no selectable text, it converts the page into an image and lets MedGemma "look" at it using vision.
3. **AI extracts, Python math decides (`flagger.py`):** We never trust an AI model to guess if a lab number is High or Low—AI models can make math mistakes. Instead, MedGemma only copies the numbers and reference ranges into a strict JSON table. Then simple, deterministic Python `if/else` code compares each value to `ref_low` and `ref_high` and color-codes it (Green = Normal, Red = High, Blue = Low, Grey = Unknown).
4. **Safe plain-English summary (`summarizer.py`):** Finally, we send *only* the High/Low rows back to MedGemma to write 3–4 simple sentences explaining what those tests measure in everyday words—never diagnosing any disease, never suggesting medicine, and always ending with a clinician disclaimer.

---

## Evaluation Results

Evaluated on all **9 synthetic lab reports** (44 total ground-truth tests across CBC, lipid panel, liver function, thyroid panel, glucose/HbA1c, electrolytes, iron/vitamins, messy OCR text, and a skewed/noisy scanned image-only PDF) using `medgemma-2-E4B-it-UD-IQ3_XXS` (`temperature = 0.0`):

### Aggregate Metrics

| Metric | Score |
| --- | --- |
| Test Name Match Accuracy | **44/44 (100.0%)** |
| Value Match Accuracy | **44/44 (100.0%)** |
| Unit Match Accuracy | **44/44 (100.0%)** |
| Flag Accuracy (Code vs Ground Truth) | **44/44 (100.0%)** |
| JSON Failure Rate | **0/9 (0.0%)** |
| Average Time per Report | **41.37s** |

### Per-Report Breakdown

| Sample | Type | GT Tests | Extracted | Name Match | Value Match | Unit Match | Flag Match | JSON Failed | Retried | Time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| `01_cbc_clean.txt` | TXT | 6 | 6 | 6/6 | 6/6 | 6/6 | 6/6 | No | No | 57.89 |
| `02_lipid_panel.txt` | TXT | 5 | 5 | 5/5 | 5/5 | 5/5 | 5/5 | No | No | 40.22 |
| `03_liver_function.pdf` | PDF | 6 | 6 | 6/6 | 6/6 | 6/6 | 6/6 | No | No | 47.60 |
| `04_thyroid_panel.pdf` | PDF | 4 | 4 | 4/4 | 4/4 | 4/4 | 4/4 | No | No | 32.28 |
| `05_glucose_hba1c.txt` | TXT | 5 | 5 | 5/5 | 5/5 | 5/5 | 5/5 | No | No | 39.52 |
| `06_electrolytes_cmp.pdf` | PDF | 6 | 6 | 6/6 | 6/6 | 6/6 | 6/6 | No | No | 47.38 |
| `07_iron_vitamins.txt` | TXT | 4 | 4 | 4/4 | 4/4 | 4/4 | 4/4 | No | No | 31.66 |
| `08_messy_ocr_hard.txt` | TXT | 4 | 4 | 4/4 | 4/4 | 4/4 | 4/4 | No | No | 35.72 |
| `09_scanned_skewed_hard.pdf` | PDF | 4 | 4 | 4/4 | 4/4 | 4/4 | 4/4 | No | No | 40.09 |

Full raw report saved at [`results/eval_results.md`](results/eval_results.md).

---

## Limitations & Failure Cases (Honest Notes)

1. **Comparator ambiguity in reference intervals (caught & fixed during eval):** In our first evaluation run, `02_lipid_panel.txt` scored `1/5` on Value Match and `2/5` on Flag Match (`41/44` overall). The 3-bit quantized model saw single-sided reference bounds like `< 200` in the `Reference Interval` column and set `value: null`, while `flagger.py`'s fallback parser mistook `< 200` at the end of `raw_text` for a `<`-prefixed test value. Clarifying the extraction rule in `config.py` and adding a reference-bound guard in `flagger.py` resolved this to `5/5`, though unusual multi-column layouts from unfamiliar labs can still trigger similar ambiguity.
2. **Latency on consumer 4 GB VRAM hardware:** Running `llama-server` with partial GPU offload averages **~41s per report** (and ~10–25s for the second summary call), whereas disabling `--reasoning off` initially caused long hidden reasoning traces (~90–100s+ per report).
3. **Scanned PDF page limit & image resolution:** Image-only PDFs are capped at `MAX_PDF_PAGES_FOR_VISION = 4` pages and default `llama-server` image token caps (`280` tokens) to fit within a `4096` context on 4 GB VRAM; dense multi-page scanned tables with tiny fonts may lose accuracy.
4. **No unit conversion:** `flagger.py` compares numeric values directly against the report's printed `ref_low`/`ref_high` assuming matching units. If a report prints mismatched units between the result and reference range, deterministic comparison would be inaccurate.
5. **Small synthetic benchmark:** Our 9 samples are fake reports designed to test edge cases (`<0.5`, `<5`, `>1000`, missing ranges, missing units, messy OCR, skewed scan) rather than a large multi-hospital clinical dataset.

---

## Safety & Architecture Guarantees

- **Not a medical device:** Clearly labeled *"Demo only. Not for clinical use."* in the UI and documentation.
- **Separation of extraction vs. flagging:** MedGemma 2 E4B is strictly forbidden from deciding `Normal`, `High`, or `Low`. All range comparisons are executed deterministically in Python (`flagger.py`), making threshold behavior 100% auditable and unit-testable.
- **Constrained summarization:** The second model call receives **only** `High`/`Low` flagged rows, is instructed never to diagnose or recommend treatment, and `summarizer.py` programmatically enforces the final sentence: *"This is not a medical diagnosis. Please consult a qualified clinician."*

---

## Future Improvements

- **Unit normalization:** Convert between SI and conventional units (e.g., `mmol/L` ↔ `mg/dL`) using analyte-specific molecular weights.
- **HL7 FHIR export:** Emit validated `DiagnosticReport` and `Observation` JSON bundles alongside CSV export.
- **Batch & multi-page table stitching:** Merge lab tables that span across page breaks in long inpatient PDFs.
- **Confidence & provenance highlighting:** Highlight exact bounding boxes on uploaded PDF/image pages for each extracted number so clinicians can visually verify in one glance.
