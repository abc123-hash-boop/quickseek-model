# QuickSeek AI

QuickSeek AI is a local-first desktop search assistant for Windows and Linux. It combines fast deterministic search with a compact, CPU-friendly natural-language understanding (NLU) encoder.

## Product principles

- Fully local by default: indexed file contents and queries are not uploaded.
- Keyword search never depends on the AI model.
- The model interprets search intent and constraints; it does not generate shell commands or perform file operations.
- Rust validates all structured query output before execution.
- Load the NLU model on demand and allow it to unload after an idle period.
- Target Windows and Linux from a shared Rust core.

## Architecture direction

- Desktop: Tauri 2 + React + TypeScript
- Core/search/indexing: Rust
- Metadata and full-text index: SQLite + FTS5, with a dedicated Chinese tokenization strategy
- NLU: pretrained non-autoregressive Transformer encoder, fine-tuned for intent classification, BIO entity extraction, and filter/slot prediction
- Runtime: ONNX Runtime CPU, with INT8 quantization evaluated against FP32
- Semantic retrieval: a later milestone; embeddings require contrastive training and are not assumed to work well out of the box

## Current milestone

**M1 — NLU Base Encoder Benchmark**

No base encoder has been selected yet. Candidate models must be compared on multilingual search-query understanding, tokenizer behavior on paths and file metadata, model size, CPU latency/RAM, ONNX export and quantization, and license suitability.

See [M1 benchmark plan](docs/M1-BASE-MODEL-BENCHMARK.md).

## Repository status

This repository is being initialized. Benchmark measurements and model-selection decisions will be recorded only after reproducible tests; targets in planning documents are not measured results.
