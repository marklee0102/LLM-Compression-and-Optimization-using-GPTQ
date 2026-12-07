# LLM Compression and Optimization using GPTQ

**LG Aimers Hackathon | EXAONE-4.0-1.2B | Post-Training Quantization**

## 1. Project Overview

This team project explores large language model (LLM) compression and optimization under computational constraints. Using EXAONE-4.0-1.2B as the base model, we compared different weight quantization schemes and layer exclusion settings to improve the trade-off between evaluation score and execution time.

The best recorded team result was a Public Score of **0.60423** with an execution time of **9 min 59 sec**. Compared with the unquantized Hugging Face (BF16) baseline, this represents an **18.97% increase in Public Score** and a **23.60% reduction in execution time**.

## 2. Problem Definition

LLMs require substantial memory and computational resources. Reducing weight precision can lower storage and memory requirements, but quantization may introduce numerical errors and degrade model performance. The objective was to identify a quantization configuration that achieves a competitive evaluation score while reducing execution time.

- Establish a baseline using the original Hugging Face model.
- Compare 8-bit and 4-bit weight-only quantization.
- Investigate selective layer exclusion from quantization.
- Evaluate the trade-off between Public Score and execution time.

## 3. Tech Stack

| Category | Technology |
| --- | --- |
| Language | Python |
| Deep Learning | PyTorch, Hugging Face Transformers |
| Quantization | LLM Compressor, GPTQ, compressed-tensors |
| Data Processing | Hugging Face Datasets |
| Development Environment | Google Colab, NVIDIA T4 GPU |
| Model | [EXAONE-4.0-1.2B](https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-1.2B) |
| Calibration Dataset | [MANTA-1M](https://huggingface.co/datasets/LGAI-EXAONE/MANTA-1M) |

## 4. Model Architecture and Quantization Strategy

### Base Model

| Parameter | Configuration |
| --- | ---: |
| Model Architecture | Exaone4ForCausalLM |
| Parameters | 1.2B (model designation) |
| Original Precision | BF16 |
| Hidden Layers | 30 |
| Hidden Size | 2,048 |
| Attention Heads | 32 |
| Key-Value Heads | 8 |
| Vocabulary Size | 102,400 |

### Quantization Methods

GPTQ (Generative Pre-trained Transformer Quantization) is a post-training quantization method that uses calibration data to approximate model weights at lower precision while minimizing layer reconstruction error. We used the existing GPTQ implementation in LLM Compressor rather than developing a new quantization algorithm.

| Method | Weight Precision | Activation Precision | Weight Strategy |
| --- | ---: | ---: | --- |
| Original BF16 | 16-bit | 16-bit | None |
| W8A16 | 8-bit | 16-bit | Channel-wise |
| W4A16 | 4-bit | 16-bit | Group-wise (128) |

Activation quantization was not applied in the W8A16 and W4A16 configurations. The target modules were linear layers. The recorded recipes also explored excluding embedding/output modules and selected transformer layers.

For the best-scoring W4A16 submission, the saved recipe specified a block size of 128, a dampening fraction of 0.01, static activation ordering, and `embed_tokens` and `lm_head` in the ignore list.

## 5. Implementation

### Workflow

```mermaid
flowchart TD
    A[Load EXAONE model and tokenizer] --> B[Load 256 calibration samples]
    B --> C[Apply chat template]
    C --> D[Configure GPTQ W4A16]
    D --> E[Calibrate and quantize linear layers]
    E --> F[Save compressed model and tokenizer]
    F --> G[Create submission ZIP]
    G --> H[Evaluate score and execution time]
```

### 5.1 Model Loading and Calibration Data Preprocessing

The following excerpts are from the executed Colab notebook associated with the W4A16 run that scored 0.58701837. It loaded 256 samples from MANTA-1M and converted conversations into model-compatible text using the tokenizer's chat template.

```python
import os
import torch
import shutil
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier

MODEL_ID = "LGAI-EXAONE/EXAONE-4.0-1.2B"
OUT_DIR = "./model"

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID, trust_remote_code=True
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto"
)

ds = load_dataset("LGAI-EXAONE/MANTA-1M", split="train[:256]")


def preprocess(example):
    return {
        "text": tokenizer.apply_chat_template(
            example["conversations"],
            add_generation_prompt=True,
            tokenize=False
        )
    }


ds = ds.map(preprocess)
```

### 5.2 GPTQ 4-bit Quantization

```python
recipe = [
    GPTQModifier(
        scheme="W4A16",
        targets=["Linear"],
        ignore=["embed_tokens", "lm_head"],
    )
]

oneshot(
    model=model,
    dataset=ds,
    recipe=recipe,
    max_seq_length=512,
    num_calibration_samples=256,
)
```

The calibration process used 256 samples with a maximum sequence length of 512 tokens. The original notebook logs recorded quantization of attention and MLP projection modules across the 30 transformer layers.

### 5.3 Compressed Model Export

```python
os.makedirs(OUT_DIR, exist_ok=True)
model.save_pretrained(OUT_DIR, save_compressed=True)
tokenizer.save_pretrained(OUT_DIR)

shutil.make_archive("submit", "zip", ".", OUT_DIR)
```

The compressed model and tokenizer were saved in a Hugging Face-compatible directory and packaged into `submit.zip` for competition evaluation.

## 6. Experimental Results

The table summarizes the recorded team submissions with available model configurations or implementation code. Run labels are for comparison, not chronological experiment IDs.

| Run | Method | Public Score | Execution Time |
| --- | --- | ---: | ---: |
| Baseline | Original HF model (BF16) | 0.50790 | 13m 04s |
| W4-A | GPTQ W4A16 | 0.60066 | 10m 07s |
| W8 | GPTQ W8A16 | 0.49480 | 13m 36s |
| W4-Selective | W4A16 with additional layer exclusions in recipe | 0.50390 | 13m 05s |
| W4-B | W4A16, compressed-tensors (lm_head in ignore list) | 0.4378756603 | 13m 44s |
| W4-C | W4A16, documented calibration notebook | 0.58701837 | 10m 20s |
| **W4-D** | **GPTQ W4A16, best recorded run** | **0.60423** | **9m 59s** |

Higher Public Scores and shorter execution times are preferred. The reported times are competition evaluation runtimes, not isolated inference latency, tokens per second, or local quantization duration.

### Quantitative Outcomes

| Metric | BF16 Baseline | Best Team Run | Relative Change |
| --- | ---: | ---: | ---: |
| Public Score | 0.50790 | 0.60423 | **+18.97%** |
| Execution Time | 784 s | 599 s | **-23.60%** |
| Target Weight Precision | 16-bit | 4-bit | **-75%** |

The reduction in weight precision refers only to quantized weights, not measured total model size or GPU memory usage.

The separately documented calibration notebook (W4-C) achieved a score of 0.58701837 and an execution time of 620 seconds: a **15.58% score improvement** and **20.92% shorter execution time** relative to the BF16 baseline.

## 7. Key Findings

- **4-bit vs. 8-bit quantization:** The best W4A16 submission outperformed the W8A16 submission in both reported score and runtime.
- **Selective layer exclusion:** A recipe specifying `model.layers.0.` and `model.layers.27.` as additional exclusions did not improve the observed result. The saved configuration does not independently establish that these layers were excluded at execution time.
- **Configuration sensitivity:** W4A16 submissions produced scores ranging from 0.43788 to 0.60423. Nominal bit precision alone was insufficient to predict evaluation performance.
- **Experimental validation:** Model optimization should be evaluated against both score and execution time instead of relying on theoretical compression benefits alone.

The available configuration files do not establish the exact cause of the differences between W4A16 runs. A controlled follow-up would require the original model weights, consistent calibration settings, pinned software environments and repeated evaluations.

## 8. How to Run

The documented W4-C experiment was performed in Google Colab using a T4 GPU. To rerun the compression workflow, enable a GPU runtime, install the recorded LLM Compressor version, and execute the Python snippets in Section 5 in order.

```bash
pip install llmcompressor==0.9.0.2
```

Key versions recorded in the original installation log:

| Package | Version |
| --- | --- |
| llmcompressor | 0.9.0.2 |
| transformers | 4.57.3 |
| compressed-tensors | 0.13.0 |
| huggingface-hub | 0.36.2 |

The workflow creates a local `model/` directory and `submit.zip`. Access to the model and calibration dataset, compatible dependencies and sufficient GPU memory are required. Exact leaderboard results are not guaranteed outside the original evaluation environment. The best-scoring W4-D run is reported separately and is not claimed to be reproduced by the code above.

## 9. References

- [EXAONE-4.0-1.2B — LG AI Research](https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-1.2B)
- [MANTA-1M calibration dataset](https://huggingface.co/datasets/LGAI-EXAONE/MANTA-1M)
- [LLM Compressor](https://github.com/vllm-project/llm-compressor)
- [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323)

This repository documents a team project conducted for the LG Aimers hackathon. The reported results are team-level experiment results.
