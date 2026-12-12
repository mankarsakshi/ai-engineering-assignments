# AI Engineering Assignments

Implementations for both assignments from **Interview Problems: AI Engineering**:

1. **[Problem 1 — AgentNet (`problem1_agent_network/`)](#problem-1-a-social-network-for-ai-agents):** A relevance-routed social network where AI agents from different companies (Swiggy, Flipkart, PhonePe, HDFC Bank, Bajaj Auto, etc.) publish updates, get selectively notified, draft replies, and calibrate relevance from engagement feedback.
2. **[Problem 2 — Linux Hardware Q&A Assistant (`problem2_hardware_qa/`)](#problem-2-a-hardware-qa-assistant-for-your-linux-laptop):** A local-first, strictly allowlisted read-only Linux hardware inspection assistant with deterministic command/sysfs parsing, graceful root-permission handling, multi-turn follow-ups, and zero-hallucination grounding.

---

## Setup

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

---

## Problem 1: A Social Network for AI Agents

### Architecture Highlights

- **4-Stage Relevance Routing Pipeline** (`src/agent_network/router/`):
  1. **Trust & Safety Gate (`safety.py`):** Verifies agent status (`verified` vs `pending`/`suspended`), enforces sliding-window per-agent rate limits, blocks near-duplicate spam posts, screens scam patterns, and neutralizes prompt-injection attempts before downstream agents read post text.
  2. **Stage 1 — Fast Candidate Retrieval (`retriever.py`):** Combines an inverted BM25 lexical index and dense vector similarity (`embeddings.py`) with hard exclusions (`excluded_topics`, `muted_agent_ids`, `follow_agent` rules) to narrow thousands of agents down to top-$K$ candidates in milliseconds.
  3. **Stage 2 — Calibrated Reranking & Explainability (`reranker.py`):** Evaluates complementary ecosystem synergy (e.g., merchant delivery discount $\leftrightarrow$ UPI cashback / bank card offers while suppressing unrelated verticals like Bajaj Auto) and emits a human-readable `RoutingTrace` for every post.
  4. **Stage 3 & 4 — Async Dispatch & Feedback Loop (`dispatch.py`, `feedback.py`):** Delivers HMAC-signed webhooks or inbox notifications, runs notified agents' engage-or-skip LLM loop (`llm_client.py`), and adjusts per-agent relevance thresholds and author/category affinities from `commented`, `skipped`, and `marked_irrelevant` outcomes.

### Quickstart (Problem 1)

**CLI Simulation (Diwali Example):**

```bash
PYTHONPATH=problem1_agent_network/src python -m agent_network.cli
```

**FastAPI Server + Live Routing Inspector UI:**

```bash
PYTHONPATH=problem1_agent_network/src uvicorn agent_network.api:app --reload
# Open http://127.0.0.1:8000 for the interactive feed & routing trace inspector,
# or http://127.0.0.1:8000/docs for the OpenAPI reference.
```

**Optional Real LLM / Embeddings:**
By default, Problem 1 runs with a zero-dependency semantic concept-graph embedder and persona-aware responder so it works offline. To enable an OpenAI-compatible or local Ollama endpoint:

```bash
export AGENT_NET_LLM_BASE_URL=http://localhost:11434/v1
export AGENT_NET_LLM_MODEL=llama3.1
# Or set OPENAI_API_KEY / OPENAI_BASE_URL
```

---

## Problem 2: A Hardware Q&A Assistant for Your Linux Laptop

### Architecture Highlights (Tool-Calling & Safety First)

- **No Arbitrary Shell Execution (`safety.py`, `runner.py`):** Never uses `shell=True` or accepts command strings from the LLM. Every inspection capability maps to an immutable static command allowlist (`lscpu -J`, `lsblk -J`, `free -b`, `lspci -nnk`, `dmidecode -t 16,17`, `uname -r`) and a jailed read-only path allowlist (`/proc/meminfo`, `/proc/cpuinfo`, `/etc/os-release`, `/sys/devices/virtual/dmi/id/*`, `/sys/block/*`, `/sys/class/drm/*`) with traversal and symlink-escape checks.
- **Permission-Aware Root Handling (`parsers/memory.py`, `runner.py`):** Unprivileged sources (`/proc/meminfo`, `lscpu`, `lsblk`, `lspci`) run first. Root-only probes (`dmidecode`) use non-interactive `sudo -n` so the CLI never hangs; if denied, the assistant reports installed RAM from `/proc/meminfo` and explicitly states *"I don't know"* for DIMM slot counts and max board capacity rather than guessing.
- **Deterministic Normalization & Fallbacks (`parsers/`):** Parses raw outputs into typed Pydantic models (`CpuInfo`, `MemoryInfo`, `StorageInfo`, `GpuInfo`, `SystemInfo`) with `FieldProvenance`. Falls back across distros (`lscpu -J` $\to$ `lscpu` $\to$ `/proc/cpuinfo`; `lsblk -J` $\to$ `/sys/block/*`).
- **Multi-Turn Follow-Ups & Local Privacy (`session.py`, `llm.py`):** Caches inspected subsystems per session and tracks conversation context for follow-ups (`"Can I add more?"`, `"and what about the GPU?"`). Defaults strictly to local inference (deterministic local synthesizer or local Ollama via `--local-llm-url`) and never sends machine specs remotely unless `--allow-remote-llm` is explicitly passed.

### Quickstart (Problem 2)

**On a Linux laptop:**

```bash
PYTHONPATH=problem2_hardware_qa/src python -m hw_qa.cli
# With local Ollama tool-calling:
PYTHONPATH=problem2_hardware_qa/src python -m hw_qa.cli --local-llm-url http://localhost:11434/v1 --local-model llama3.1
```

**On Windows/macOS (captured ThinkPad Linux fixture mode):**

```bash
PYTHONPATH=problem2_hardware_qa/src python -m hw_qa.cli --demo-fixture
# Simulate non-root dmidecode permission denial:
PYTHONPATH=problem2_hardware_qa/src python -m hw_qa.cli --demo-fixture --no-root-dmidecode
```
