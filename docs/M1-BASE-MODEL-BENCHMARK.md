# M1 — QuickSeek NLU Base Model Benchmark

**Status:** Planned  
**Decision:** No base checkpoint selected  
**Purpose:** Select a compact pretrained, non-generative multilingual encoder suitable for fine-tuning as a search-specific NLU model and running locally on CPU.

## 1. Scope

Compare at least three candidate encoder checkpoints before building the training dataset. Do not select a model from parameter count or leaderboard scores alone.

The first model is a discriminative encoder, not a chat model and not an autoregressive text generator. The intended first fine-tuning tasks are:

1. Intent classification
2. BIO token classification for search entities
3. Filter/slot classification and normalization

A semantic projection head is optional for M1 and belongs to a later evaluation unless a candidate already provides a useful, license-compatible starting point. Strong semantic embeddings must not be assumed without task-specific contrastive training.

## 2. Candidate selection policy

Build a shortlist of at least three genuinely multilingual encoder checkpoints. Include compact/distilled candidates where technically appropriate and one stronger multilingual reference model to establish an accuracy ceiling.

For every candidate, record:

- Exact Hugging Face model ID, immutable revision/commit, and upstream model card
- Architecture, layer count, hidden size, attention heads, parameter count
- Native tokenizer files, vocabulary size, maximum sequence length, and tokenizer license
- Model license and redistribution/commercial-use constraints
- Original checkpoint size and exported ONNX size
- FP32 and INT8 CPU latency, throughput, and peak resident memory
- ONNX export success and numerical/quality parity
- Fine-tuning compatibility for intent, BIO tagging, and filter heads

Do not replace a pretrained model's tokenizer or arbitrarily shrink its hidden dimensions. Preserve the checkpoint's tokenizer-to-embedding mapping.

## 3. Evaluation corpus

Create a fixed, versioned probe set before comparing candidates. It should include Chinese, English, and mixed-language queries, with cases covering:

- Natural language requests and short keyword queries
- File and folder names, extensions, and mixed-case suffixes
- POSIX and Windows paths, spaces, Unicode, punctuation, and long filenames
- Dates, relative dates, sizes, units, comparison operators, and negation
- Application names and system-setting phrases
- Incomplete queries, colloquial phrasing, typos, and ambiguous requests
- Multiple simultaneous constraints

Keep model-selection probes separate from the eventual train/validation/test data. Avoid leakage from templates or near-duplicate examples.

## 4. Tokenizer probes

For each candidate, inspect token IDs and token counts for representative examples, including:

- `/home/user/Documents/项目报告.pdf`
- `C:\\Users\\Alice\\Downloads\\budget-2026.xlsx`
- `找上周修改过的大于 100 MB 的 PDF`
- `find screenshots from yesterday larger than 5MB`
- `打开 VS Code`
- `最近下载的 .tar.gz 文件`

Record truncation, fragmentation of extensions and path components, handling of CJK text, and whether special tokens or normalization alter filenames.

## 5. Runtime benchmark protocol

Use the same hardware, OS, thread settings, input batch, and warm-up policy for all candidates. Record hardware and software versions in every report.

Measure separately:

- Cold model load time
- Warm single-query latency (P50/P95)
- Batch throughput
- Peak and steady-state resident memory
- CPU utilization and thread scaling
- FP32 versus INT8 dynamic-quantized latency and quality
- ONNX export/runtime compatibility

Do not mix model-load time into warm inference latency. Report results rather than treating proposed targets as achieved facts.

## 6. Quality evaluation

M1 is a base-model feasibility benchmark, not final NLU acceptance. Use a small, consistently labeled probe set to compare:

- Tokenizer suitability for search-domain strings
- Fine-tuning feasibility for intent classification and token-level tagging
- Stability on mixed Chinese/English and malformed/incomplete queries
- ONNX numerical parity and quantization impact

Final task accuracy and F1 must be measured after supervised fine-tuning on the project dataset.

## 7. Decision rubric

Choose the model with the best measured balance of:

1. Multilingual and search-domain tokenization suitability
2. Fine-tuning quality and stability
3. CPU latency and memory footprint
4. ONNX/INT8 deployment reliability
5. License clarity and redistribution compatibility

A larger reference model may be retained as an accuracy baseline even if it is not selected for deployment.

## 8. Deliverables

- Candidate shortlist with exact revisions and licenses
- Reproducible tokenizer probe results
- Benchmark scripts/configuration and environment record
- FP32/INT8 ONNX artifacts for candidates that successfully export (do not commit large model binaries unless explicitly intended)
- Results table with measured latency, memory, and quality
- Written selection rationale and known limitations

## 9. Exit criteria

M1 is complete when at least three candidates have been evaluated using the same protocol, licensing has been checked against upstream sources, and one candidate is selected with evidence. If no candidate meets the product constraints, document the trade-off and revise the shortlist rather than silently lowering the requirements.

## 10. Non-goals

- Building a chat assistant or autoregressive generator
- Letting the model emit executable shell commands
- Claiming semantic retrieval quality without contrastive evaluation
- Claiming CPU latency, memory, or accuracy targets before measurement
- Committing large model weights to Git by default
