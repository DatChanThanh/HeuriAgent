# HeuriAgent — revision implementation (v5 — autonomous or manual corpus construction)

This is a rebuilt implementation based on the user's SigAgent archive and the supplied revision/response excerpts. It is **not** the exact historical code that produced the published numbers. No historical experimental result has been regenerated or altered. The original archive contained LightweightCNN, train/test loaders, test-set candidate selection, a physics bonus, single-sample XAI, and five local papers. Those are not the new protocol. `legacy/` preserves historical files; do not use or publish that directory without inspection. `docs/` includes response excerpts for private traceability.

## 1. Environment

Python 3.11 or newer. Install PyTorch/torchvision builds appropriate for your CUDA system, then install the remaining requirements. Run commands from this project root.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests
```

Local LM Studio must serve the actual model on `http://localhost:1234/v1`. Verify model ID, checkpoint, quantization and LM Studio version and fill `configs/default.json`; no versions are invented. The API settings are temperature 0.3, max tokens 4000. Extra decoding settings are configurable. Network/API failure is not evidence of a completed experiment.

### Local API preflight

Start LM Studio's local server and load the actual DeepSeek-Coder-V2 checkpoint. Set `llm.model` to the exact server model ID. `agents/llm_client.py` is the single shared connection module; `graph/evolution_cycle.py` constructs the client and passes it to Research, Planner, Coder and Reviewer. Reviewer sends a completion in hybrid mode after static checks. `LM_STUDIO_API_KEY` is optional unless server authentication is enabled. No DeepSeek cloud API key is required.

```bash
python check_llm.py
python check_llm.py --probe
```

The first command requests `/v1/models`, lists available IDs and checks the configured ID. The second additionally sends one real `/v1/chat/completions` request. The preflight log is separate from research runs. The default temperature and max token count remain 0.3 and 4000.

## 2. Dataset and training — three paths

Edit the three entries in `configs/dataset.yaml` (`data.train`, `data.validation`, `data.test`) or pass the paths on the command line. All three must be distinct and non-nested. Each split is an ImageFolder with the 12 original class folders (DSB-AM or DSBAM). Example:

```text
D:/dataset/train/B-FM/*.png
D:/dataset/validation/B-FM/*.png
D:/dataset/test/B-FM/*.png
```

The loader retains original numeric class mapping, resizes to 224×224, converts to RGB tensor and uses the original mean/std 0.5. Verify that this is the intended export/normalization. This program consumes already generated SPWVD images. The supplied MATLAB generator is included unchanged in `dataset_generator/`; original split manifests and generated images were not supplied. Distinct folders do not prove statistical independence; verify that signal IDs, waveform instances, and noise realizations are separated using the original split manifest.

```bash
python train.py --train "D:/dataset/train" --validation "D:/dataset/validation" --test "D:/dataset/test" --checkpoint checkpoints/mobilenetv2.pt
```

Training uses MobileNetV2, Adam (0.001), 60 maximum epochs, patience 10, batch size 32. `weights: null` means random initialization, not a claim about the historical model. Configure pretrained weights only if justified by the real protocol. Checkpoint selection uses validation loss. Test is not loaded by training. Search uses only the frozen checkpoint and validation accuracy. The old LightweightCNN weights are incompatible. A real MobileNetV2 checkpoint is needed.

## 3. RAG — autonomous or manual ten-paper corpus

The active corpus begins empty. The old proposed v4 manifest and one MobileViT PDF are preserved separately in `legacy/v4_proposed_corpus/` and are not used by the new pipeline. This is a new revision corpus, not evidence of the historical experimental corpus. All preparation commands run from the project root.

### Option A: automatic discovery and corpus preparation

Start LM Studio and verify the local model using `python check_llm.py --probe`. Set `IEEE_XPLORE_API_KEY` for IEEE Xplore if available; `SEMANTIC_SCHOLAR_API_KEY` is optional. arXiv requires no API key. Research Agent asks the local LLM to propose 6–10 short academic queries from `rag.discovery.objective`. It calls the three public APIs, removes duplicate DOI/arXiv/title identities, filters by publication year (default 2021–2026), ranks relevance and topic coverage, and attempts provider-supplied open-access PDF URLs. It checks the PDF header, text, size, content hash and title evidence. Ranking is heuristic, not scientific peer review. It collects ten successful distinct local PDFs and up to five nonduplicate external provider abstracts. The command saves search phrases, raw LLM query response, returned metadata, provider diagnostics, selection scores and download outcomes. It does not invent missing papers or bypass paywalls.

```bash
python discover_papers.py auto
python prepare_corpus.py --status
# Review corpus_manifest.json and external_records.json, then freeze:
python prepare_corpus.py --lock
```

To freeze immediately after all ten PDFs pass validation, use `python discover_papers.py auto --freeze` instead. `--configured-queries` explicitly uses the configured fallback queries without an LLM; a failed LLM query plan is reported rather than silently substituted. If fewer than ten PDFs can be downloaded, the selection report remains but no completed corpus is committed. Choose a fresh `--corpus` directory and `--output` report name to try a new snapshot, or use the manual route. Update `rag.corpus` in the config when using a different corpus for experiments.

### Option B: your own ten papers

Place exactly ten readable PDFs with any filenames in `knowledge_base_v2/papers/`. No predetermined titles or arXiv IDs are required. Optionally supply `knowledge_base_v2/manual_metadata.json` mapping each exact filename to verified title, authors, publication year, DOI, venue and URL. The registration script otherwise records embedded PDF metadata or filename as **unverified**, without inventing missing bibliographic information. Review/correct the metadata before publication.

```bash
python prepare_corpus.py --manual
python prepare_corpus.py --status
# Optional: collect real supplementary external records:
python discover_papers.py search
python discover_papers.py select-external
# Or approve specific real record IDs using freeze-external --ids ...
python prepare_corpus.py --lock
```

If external retrieval is not used, `external_records.json` remains `[]`. That is zero supplementary records, not five. The lock verifies ten distinct readable PDFs, hashes, manifest and external snapshot. Existing locked corpora cannot be overwritten by preparation commands. Do not run online retrieval inside an experiment. Keep the snapshot and the exact logs; respect rights for sharing full PDFs and provider abstracts.

### Dual-Database RAG

Before experimental retrieval, cache the embedding model and pin its actual revision in `configs/default.json`:

```bash
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
```

The existing `ResearchAgent.ingest()` reads all ten locked PDFs, extracts equation neighborhoods (300 characters before and after), routes prose into architectural and mathematical streams, and chunks text with size 800 and overlap 150. Both independent FAISS indices are constructed in memory from the same corpus. Top-4 per stream; mixed RAG retrieves top-8 from the combined chunk pool. Evidence fusion passes retrieved chunks, provenance and up to five frozen external abstracts into the local LLM. PDF equations may be imperfectly extracted; the streams are rule-based and not guaranteed semantically exclusive. See `docs/CORPUS_AUTOMATION.md` for details. `rag.mode` remains `frozen` in experiments. No online academic search happens in the evolutionary loop.

## 4. XAI — adaptive regions

Set `xai.frequency_axis` to the actual export convention (`low_at_bottom`, `low_at_top`, or `centered_signed`). Default null intentionally blocks XAI search. The engine uses five fixed validation samples per class (60 total) and ground-truth Grad-CAM on the last convolutional layer. CAMs are resized to 224×224, min-max normalized, and the adaptive region is the set of pixels with activation ≥0.5. For each sample, compare the CAM-weighted mean absolute frequency with the original SPWVD magnitude-weighted mean absolute frequency. A lower activation centroid gives low-frequency focus; otherwise a mask touching either temporal boundary gives temporal-edge focus; otherwise general. No fixed spatial boxes are used. Average mutually exclusive focus occurrence fractions within each class and then across classes equally. Select the highest aggregate rate; ties resolve low-frequency → temporal-edge → general. Invalid/constant maps are excluded; any class without valid maps triggers the fixed fallback. The templates in `prompts/xai_feedback.json` are exact, not illustrative. Grad-CAM is not proof that a region contains noise.

For physical centroid comparison, the default `magnitude_source: sidecar` requires an original 224×224 magnitude array next to every chosen image (`sample.png` → `sample.npy`). If the stored images are verified monotonic grayscale magnitude images, you can explicitly set `grayscale_proxy`; RGB colormaps are not generally valid magnitude encodings. This axis and magnitude choice needs your dataset exporter. The rule thresholds, sample selection and tie policy are **new implementation decisions** and must match the final manuscript and experiments. Fig. 2's central/low/edge labels are illustrative; the code uses a magnitude-weighted input reference rather than a fixed central box.

## 5. Evolution search

Generated Python is executed in disposable subprocesses with timeouts, AST restrictions, analytical FLOP checks and shape/non-finite/determinism checks. **This is not a security sandbox.** Run in an isolated VM/container with only necessary read-only data/checkpoint mounts, no sensitive files/credentials, and restricted network for candidate workers. Use a trusted local model. Explicit `--allow-generated-code` is required. The gate rejects unsupported ATen operators rather than pretending they cost zero. It checks the 100K registered-parameter ceiling plus a stricter zero-parameter rule, and estimated 100 MFLOPs/input; FLOPs are estimates, not measured latency or formal complexity proof.

```bash
python main.py --config configs/default.json --configuration full --run-dir runs/full_seed0 --seed 0 --allow-generated-code
```

15 generations × 4 slots = 60 candidate-generation cycles. Internal generation up to 3 attempts per generation/review round, 3 review rounds, 2 executions with up to 3 repair rounds before execution 2. The fixed fallback is explicitly recorded and passed through deterministic Reviewer rules and the same independent parameter/FLOPs/runtime gate. Fitness is validation accuracy, no physics bonus. Candidate code, actual LLM requests/responses, diagnostic rules, selected indices, memory, validation scores and failures are stored per run. The baseline checkpoint hash is recorded. Logs never overwrite legacy results. No backpropagation updates the frozen CNN.

Configurations: `full`, `single_agent`, `no_roles`, `mixed_rag`, `fitness_only`, `random_feedback`, `fixed_expert`. `single_agent` has no RAG/XAI or extra review/repair; common mandatory safety gates apply. `no_roles` combines planning/coding/self-review in one prompt but retains RAG, memory, XAI and static/runtime gates; the LLM interaction pattern necessarily differs. `mixed_rag` uses identical corpus and total top-8 retrieval budget. The three feedback controls use the same multi-agent generation pipeline but differ in diagnostic guidance. Run five independent seeds per config using the same checkpoint and split. Random feedback draws uniformly from the same three templates; fixed expert guidance is specified in code prior to runs. No new ablation results are bundled.

`successful_convergence_rate` is explicitly defined in this rebuild as the fraction of slots producing executable candidates above initial validation accuracy; `generation_of_best` is the generation of first strict improvement to the final best score (0 if baseline remains best). These are not automatically the historical Table II definitions. `average_llm_calls_per_candidate` includes all search calls (including generation planning/review/repair) divided by slots; initial RAG fusion call is excluded and separately counted in total LLM calls. Match these definitions to the final paper or revise the table labels. Valid architecture means at least one attempt in a slot passes the actual gate, executable means successful full validation evaluation; the two rates can differ.

### Four core agents

The full framework uses four independently defined roles (all share the same configured local LLM endpoint):

| Role | Module | Responsibility |
|---|---|---|
| Research Agent | `agents/research_agent.py` | Frozen RAG retrieval and structured knowledge synthesis |
| Planner Agent | `agents/planner_agent.py` | Mutation planning from retrieved knowledge and Evolution Memory |
| Coder Agent | `agents/coder_agent.py` | Heuristic code generation and repair from diagnostic feedback |
| Reviewer Agent | `agents/review_agent.py` | Deterministic rule checks plus optional LLM diagnostic review |

`agents/llm_client.py` and `agents/prompt_templates.py` are shared utilities, not additional agents. The single-agent ablation lives in `experiments/combined_agent.py` and is not used in full mode. The controller in `graph/evolution_cycle.py` applies the outer review/repair limits and independent runtime checks. Coder Agent owns the internal regeneration loop. Research Agent owns equation/context extraction, document ingestion, index construction and evidence ranking. Planner Agent summarizes actual validation history and XAI feedback and parses structured or plain-text plans. Reviewer Agent returns explicit rule-by-rule diagnostics and optionally requests a review from the same shared LLM endpoint. Set `search.review_mode` to `hybrid` (default, matching v2.1's LLM review) or `rule_based` (closer to the original default). A static pass does not establish runtime validity; the subprocess is not a security sandbox.

`prompts/strategies.json` restores the three original mathematical strategy families as advisory common design priors. The candidate slot and generation select them by a deterministic rotation shared across configurations. No mandatory coefficients are injected and no final champion is used as a fallback. The former minimum-helper-count and compulsory advanced-operator rules are diagnostics rather than hard gates because the manuscript allows simple deterministic improvements. This strategy policy, equation extraction, richer prompts, and rule-based checks change the search procedure; they are not purely cosmetic refactoring. Do not attribute historical experimental results to v3 without verification. Each run snapshots all prompt files, including strategy templates, and records mutation contexts and individual Coder attempt reports. Original files and logs remain in `legacy/`. See `docs/AGENT_REBUILD.md` for the changes and verification scope.

## 6. Held-out test evaluation and statistics

```bash
python evaluate.py --run-dir runs/full_seed0 --output runs/full_seed0_test --allow-generated-code
python -m experiments.statistics runs/full_seed0 runs/full_seed1 runs/full_seed2 runs/full_seed3 runs/full_seed4
```

Test evaluation occurs after validation-based selection and checkpoint hash verification. Do not use test results to guide later generations or select a run. Statistics script requires 5 distinct seeds and 60 candidate slots per run, computes sample SD and Student's t-based 95% CI from the actual new run metrics. It aggregates best **validation** accuracy, not test accuracy. If Table II reports test accuracy, aggregate the locked test results separately with that label; never mix them.

The supplied final operator is kept unchanged in `tools/final_heuristic.py` (standalone) and can be evaluated separately on a valid checkpoint:

```bash
python evaluate_final.py --config configs/default.json --split validation --output runs/final_validation
python -m experiments.benchmark --checkpoint checkpoints/mobilenetv2.pt --output runs/benchmark.json
```

The original analytical estimate is 28.82919 MFLOPs. The new dispatch-based gate measures 28.45448 MFLOPs for a concrete CPU probe using its different operation-cost convention. Both are estimates; do not relabel one as the other. Benchmark reports latency and CUDA allocator peak memory excluding SPWVD generation. No hardware latency results are fabricated.

## 7. Evidence and limits

See `docs/REVIEWER_TRACEABILITY.md` and `docs/TEST_RESULTS.txt`. The local unit and synthetic integration tests passed; real dataset, original compatible checkpoint, actual model server, complete historical corpus/retrieval records, verified generator execution, full recent manuscript and full final response are not all present. Full research runs, exact original baseline comparisons (BANANAS, EnTranNAS, NSGA-Net, CNN/Transformer comparison), SNR-level evaluation metadata and OOD experiments remain unverified/not implemented. This rebuild must not be represented as the source that generated old results. Reproduce and update the manuscript when methods/results differ. Do not publish private legacy files, user paths or logs without review.

## MATLAB dataset generator (R1.C4)
The supplied MATLAB source is preserved verbatim in `dataset_generator/` (including the audio source). `configs/dataset.yaml` records the observed settings, separate from unverified historical metadata, and is loaded by `configs/default.json`. The original split manifests are not supplied. Run `python experiments/check_dataset_splits.py` after setting the three roots. The script checks generator IDs and per-class/SNR counts; it does not create a split. SNR in filenames is a one-based index, not a dB value. See `docs/DATASET_AUDIT.md` for differences with the response. The MATLAB probe exports the actual frequency vector for inspecting XAI orientation; the original PNGs contain min-max rescaled SPWVD values, not raw magnitude sidecars. XAI defaults remain unchanged pending a confirmed frequency axis and reference representation. No historical data or results were regenerated.
