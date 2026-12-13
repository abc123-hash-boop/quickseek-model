# Model assets

Do not commit model weights to this repository.

Selected upstream model:
- Repository: https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
- Embedding dimension: 384
- Sentence pooling: attention-mask-aware mean pooling
- Maximum sequence length in the Sentence-Transformers package: 128
- License: Apache-2.0

For x86-64, evaluate the upstream `onnx/model_quint8_avx2.onnx` artifact as the broad-compatibility INT8 starting point. For ARM64, evaluate `onnx/model_qint8_arm64.onnx`. Do not assume AVX-512 artifacts are supported on every x86 CPU. Record the exact upstream commit and SHA-256 hashes in the local model manifest before release.

Required local package:
- ONNX graph selected for the detected CPU
- `tokenizer.json` from the same pinned upstream revision
- `manifest.json` containing model ID, revision, graph filename, graph SHA-256, tokenizer SHA-256, dimensions, max sequence length, pooling, normalization, and license
