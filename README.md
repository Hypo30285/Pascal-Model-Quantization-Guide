# Pascal (`sm_61`) Model Quantization Guide

![Pascal sm_61 Quantization Guide](assets/pascal_quant_guide_banner.png)

<p align="center">
  <a href="https://huggingface.co/spaces/Beer-Gut-Boomer/Pascal-sm61-Architecture-Guide"><img src="https://img.shields.io/badge/Pascal_Factory-Flagship_Suite-00E5A0?style=for-the-badge&logo=github&logoColor=000" alt="Pascal Factory"></a>
  <a href="https://huggingface.co/Beer-Gut-Boomer"><img src="https://img.shields.io/badge/Hugging_Face-Audited_GGUFs-FFD21E?style=for-the-badge&logo=huggingface&logoColor=000" alt="Hugging Face"></a>
  <a href="https://huggingface.co/spaces/Beer-Gut-Boomer/Pascal-sm61-Architecture-Guide"><img src="https://img.shields.io/badge/HF_Space-Interactive_Hub-C084FC?style=for-the-badge&logo=huggingface&logoColor=000" alt="HF Space"></a>
  <a href="https://hypo30285.github.io/pascal-factory-monitor/"><img src="https://img.shields.io/badge/Live_Monitor-Read--Only-38BDF8?style=for-the-badge&logo=githubpages&logoColor=000" alt="Monitor"></a>
</p>

**Part of [Pascal Factory by `Beer_Gut_Boomer`](https://huggingface.co/spaces/Beer-Gut-Boomer/Pascal-sm61-Architecture-Guide).**  
NVIDIA Pascal (`sm_61`, zero Tensor Cores, native INT8 `__dp4a`) paired with older workstations (such as Intel Ivy Bridge `AVX1+F16C` without `AVX2`/`FMA`/`BMI2`) places strict silicon constraints on which quantization formats run accurately and fast.

---

## Documents in This Repository

- **📄 Full Technical Paper (PDF):** [`Pascal model quantization theory and application (1).pdf`](Pascal%20model%20quantization%20theory%20and%20application%20(1).pdf)
- **📱 Mobile Reference Guide (Interactive HTML):** [`Pascal_Model_Quantization_Mobile_Reference (1).html`](Pascal_Model_Quantization_Mobile_Reference%20(1).html)
- **🌐 Web Entry Page:** [`index.html`](index.html)

---

## Quick-Reference Pascal (`sm_61`) Quantization Matrix

| Format | Status | Reason on `GP102` / `GP104` / `GP107` / `GP108` (`sm_61`) |
| :--- | :---: | :--- |
| **`Q4_K`** | **✅ Preferred** | `144 B` block (`qs[128]` = exact `128 B` cache line). Unpacks in **2 ALU ops** → native `__dp4a`. |
| **`Q6_K`** | **✅ Preferred** | Even-bitwidth high-precision linear K-quant with clean SIMD alignment. |
| **`Q8_0`** | **✅ Preferred** | Reference near-lossless linear format; automatic fallback when `ne[0] % 256 != 0 && ne[0] % 32 == 0`. |
| **`Q4_1`** | **✅ Allowed** | Linear affine 4-bit format used on architectures with `ne[0] % 256 != 0` (e.g., `Inkling-2-Mini`). |
| **`F32`** | **✅ Required** | Used for 1D norms, MoE routers, SSM/GDN/Mamba-2 states, and `ne[0] % 32 != 0` tensors. |
| **`IQ*` (`IQ4_XS`, etc.)** | **❌ Avoid** | Non-linear LUT lookups cost **9 ALU ops** (`6× __byte_perm`) per `int32` + serial Ivy Bridge SSE2 shuffles. |
| **`Q3_K` / `Q5_K` / `Q5_*`** | **❌ Avoid** | Detached high-bit arrays misalign `GP102` cache lines and waste `+22%` memory/PCIe bandwidth. |
| **`BF16` / `F16` 2D Trunks** | **❌ Avoid** | Zero native `FP16`/`BF16` tensor cores on `sm_61`; always calibrate `imatrix` on `BF16`/`F32` first, then single-pass quantize. |
| **`MXFP4` / `NVFP4`** | **❌ Avoid** | Requires `FP64` upcast to `BF16` master before single-pass Pascal linear quantization. |

---

## Mandatory Calibration Rule (*"In no hurry to get the wrong answer"*)

1. Compute **`llama-imatrix`** strictly on the **highest-precision unquantized master weights (`BF16` or `F32`)** — never on `F16` or pre-quantized `Q*`/`IQ*` files.
2. Perform a **single-pass** requantization into standard upstream **GGUF v3** (`Q4_K` / `Q6_K` / `Q8_0` + `F32` norms/routers) so every published model works identically on **Ollama**, **`llama.cpp`**, **LM Studio**, and **Pascal Factory**.

---

## Related Links

- **Flagship Suite:** [`Hypo30285/Pascal-Factory`](https://huggingface.co/spaces/Beer-Gut-Boomer/Pascal-sm61-Architecture-Guide)
- **Audited Model Vault:** [`huggingface.co/Beer-Gut-Boomer`](https://huggingface.co/Beer-Gut-Boomer)
- **Complete HF Collection:** [Pascal Factory — Complete `sm_61` Suite](https://huggingface.co/collections/Beer-Gut-Boomer/pascal-sm-61-tuned-llm-and-engine-suite-6b201cb3437f5c528d392120)
- **Q4R Race Engine:** [`Hypo30285/Qwen4-35B-A3B-Pascal-GP102-sFNX-Race`](https://github.com/Hypo30285/Qwen4-35B-A3B-Pascal-GP102-sFNX-Race)
- **Inkling-2-Mini Engine:** [`Hypo30285/Inkling-2-Mini-Pascal-sFNX`](https://github.com/Hypo30285/Inkling-2-Mini-Pascal-sFNX)
