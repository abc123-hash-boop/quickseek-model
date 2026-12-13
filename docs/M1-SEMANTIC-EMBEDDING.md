# M1 — Multilingual MiniLM semantic embedding prototype

## Decision

Use `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` directly. Do not train a new encoder for the first prototype.

Upstream model card:
https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2

The model card describes a 384-dimensional sentence embedding model covering 50 languages. Its Sentence-Transformers configuration uses a Transformer with maximum sequence length 128 followed by masked mean pooling. The model is Apache-2.0 licensed.

## Runtime plan

- Rust owns model lifecycle, batching, validation, and search integration.
- ONNX Runtime CPU executes the graph.
- The matching upstream tokenizer is used; do not substitute a different vocabulary.
- Apply attention-mask-aware mean pooling if the selected ONNX graph returns token-level hidden states.
- L2-normalize sentence vectors before storage and cosine comparison.
- Load lazily on the first semantic query; unload after a configurable idle period.
- Keyword/FTS search must continue to work when the model is missing, disabled, or still loading.

## CPU artifact selection

The upstream ONNX directory currently lists quantized artifacts for AVX2, AVX-512, and ARM64. Start by evaluating `model_quint8_avx2.onnx` on x86-64 and `model_qint8_arm64.onnx` on ARM64. AVX-512 variants are optional optimizations, not universal defaults. Confirm graph input/output names, tensor types, pooling behavior, and runtime compatibility before shipping.

## Query and document behavior

- Encode the natural-language query locally.
- Encode file names and extracted text snippets with the same model and preprocessing policy.
- Keep lexical retrieval as a parallel path.
- Merge lexical and semantic candidates using a documented ranking method; do not treat cosine similarity as a calibrated probability.
- Avoid indexing excluded system/cache/build directories by default.
- Never send file content or embeddings to a remote service.

## Acceptance checks

1. Tokenizer assets load offline from the packaged model directory.
2. ONNX graph loads on supported x86-64 and ARM64 CPU targets.
3. Batch and single-text inference produce finite 384-dimensional vectors.
4. Padding does not affect masked mean pooling.
5. Similar Chinese paraphrases rank closer than unrelated control examples in a small hand-reviewed smoke set.
6. Chinese, English, and mixed-language inputs are exercised.
7. Model-unavailable fallback leaves keyword search functional.
8. Measure cold load time, warm P50/P95 latency, peak RSS, and model package size on actual Windows and Linux systems.

No performance or retrieval-quality threshold is claimed until these tests have been run.
