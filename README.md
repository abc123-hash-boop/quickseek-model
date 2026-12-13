# QuickSeek AI

QuickSeek AI is a local-first desktop search assistant for Windows and Linux. It combines deterministic file search with multilingual semantic retrieval.

## Product principles

- Fully local by default: indexed file contents, embeddings, and queries are not uploaded.
- Keyword search never depends on the AI model.
- The encoder produces semantic embeddings; it does not generate text, shell commands, or perform file operations.
- Rust validates search filters and executes all filesystem operations.
- Load the model on demand and allow it to unload after an idle period.
- Target Windows and Linux from a shared Rust core.

## Selected semantic model

**`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`**

- Multilingual sentence encoder covering 50 languages, including Chinese and English.
- 384-dimensional sentence embeddings.
- Sentence-Transformers uses attention-mask-aware mean pooling.
- Apache-2.0 model license.
- Initial runtime target: ONNX Runtime CPU with a compatible INT8 artifact.

Model card: https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2

## Architecture

- Desktop: Tauri 2 + React + TypeScript
- Core/search/indexing: Rust
- Metadata and full-text index: SQLite + FTS5, with a dedicated Chinese tokenization strategy
- Semantic encoder: multilingual MiniLM, loaded locally through ONNX Runtime
- Hybrid retrieval: lexical results remain available independently; semantic scores are combined only when embeddings are available

## Model artifact policy

Model weights are downloaded separately and are not committed to Git. The model package must include the ONNX graph, the matching tokenizer assets, a manifest with upstream revision and SHA-256 hashes, and the exact pooling/normalization settings. CPU-specific quantized graphs must only be selected after checking runtime CPU compatibility.

## Current milestone

**M1 — Local multilingual embedding prototype**

1. Establish a Rust AI crate and a stable embedding API.
2. Package the upstream tokenizer and a compatible ONNX model outside Git.
3. Implement CPU inference, attention-mask-aware mean pooling, and L2 normalization.
4. Verify Chinese, English, and mixed-language similarity cases.
5. Benchmark cold-start, warm latency, memory, and model size on Windows and Linux.

No accuracy or latency target is claimed as achieved until measured. Intent classification and structured filter extraction remain a later fine-tuning milestone; MiniLM embeddings alone are not treated as a reliable filter parser.

## Repository status

The repository contains the initial architecture and model integration scaffold. ONNX inference and end-to-end search integration are still in progress.
