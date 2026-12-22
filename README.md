<div align="center">

# 🌱 Green Hiring Pipeline

**Tiered, data-minimal and measurable CV pre-screening.**
The large language model reads only the candidates that need it, and every claim is measured.

![Python](https://img.shields.io/badge/Python-3.13-1f4d3a)
![FastAPI](https://img.shields.io/badge/FastAPI-server--rendered-1f4d3a)
![SQLite](https://img.shields.io/badge/SQLite-single%20file-1f4d3a)
![Ollama](https://img.shields.io/badge/LLM-local%20via%20Ollama-1f4d3a)
![Tests](https://img.shields.io/badge/tests-1075%20passing-2e7d4f)

[Results](#results) · [How it works](#how-it-works) · [Privacy](#privacy-by-design) · [Quick start](#quick-start) · [Benchmark](#benchmark-and-methodology) · [Limitations](#limitations)

</div>

---

## The problem

Digital hiring creates compute and storage load that nobody needs: PDFs are kept forever, the same CV is processed again for every application, every CV is read by a large language model, and personal data outlives its purpose.

| | Conventional pipeline | Green Hiring Pipeline |
|---|---|---|
| Uploaded PDF | stored on disk | read in memory, never written to disk |
| Same CV, second application | parsed again | reused from the cache |
| Who the LLM reads | every CV, in full | only the top 5 of a posting, matched sections only |
| Ranking | LLM score | embedding similarity matrix |
| Personal data | kept indefinitely | deleted by retention rules |

## Results

Measured on one laptop with the same data for both pipelines. The success criteria were fixed **before** measuring.

![Green pipeline compared with the baseline](docs/assets/results-overview.svg)

| Criterion | Rule | Scenario A: 300 applications | Default: 111 applications |
|---|---|---|---|
| Net energy per application | green < baseline | ✅ **−67.7%** | ✅ **−31.8%** |
| LLM calls | green < baseline | ✅ 300 → 60 | ✅ 111 → 44 |
| Storage after retention | green < baseline | ✅ 9.66 MB → 213 KB | ✅ 3.78 MB → 147 KB |
| Shortlist quality (precision@10) | green ≥ baseline − 0.10 | ✅ 0.867 → 0.900 | ✅ 0.500 → 0.600 |

*Scenario A:* each CV applies once (about 100 applicants per posting). *Default:* each CV applies to two postings and 10% are repeat applications (about 37 applicants per posting). Both use 3 repeats per pipeline.

The saving is larger when a posting attracts more applicants: the baseline's LLM calls grow with every application, while the green pipeline calls the LLM only when someone **newly enters the top 5**, which happens less and less often as applications accumulate.

> **Projection, not a measurement:** at 1 million applications per year, Scenario A extrapolates linearly to **22.3 kWh → 7.2 kWh** of net energy.

### Where the energy goes

![Energy per pipeline stage](docs/assets/energy-by-stage.svg)

91% of the baseline's energy is LLM scoring. One LLM scoring call costs about 76 mWh, while embedding one CV costs about 1.8 mWh, roughly **40 times less**. Moving the expensive step to the end and giving it less to do is the whole idea.

## How it works

```mermaid
flowchart TD
    subgraph intake["1. Intake"]
        direction LR
        A([CV upload]) --> B["Text extracted<br/>in memory"]
        B --> C{{"Same CV on<br/>this posting?"}}
        C -- yes --> X([Blocked])
        C -- no --> D["Parsed by rules,<br/>or cache reused"]
        D --> F["Candidate<br/>confirms"]
    end
    subgraph screen["2. Filter and score"]
        direction LR
        G{{"Hard filters"}} -- fails --> R["Reason-coded record,<br/>application deleted"]
        G -- passes --> H["Changed sections<br/>embedded"]
        H --> I["Score<br/>matrix"]
    end
    subgraph rank["3. Rank"]
        direction LR
        J{{"Newly in<br/>the top 5?"}} -- yes --> K["Local LLM writes<br/>a short summary"]
        J -- no --> L([Ranked, anonymous list])
        K --> L
    end
    intake --> screen --> rank

    classDef cheap fill:#e8f4ec,stroke:#1f7a4d,color:#14261d
    classDef llm fill:#fde9c8,stroke:#c47f12,color:#14261d
    classDef stop fill:#eef0ef,stroke:#7d8f86,color:#14261d
    class B,D,F,H,I cheap
    class K llm
    class X,R stop
```

No LLM is used for parsing, filtering or scoring.

### Scoring: a small matrix instead of a large model

Each requirement of a posting is compared with each section of a CV. The best-matching section counts for that requirement, weighted by how strong the section is as proof.

```mermaid
flowchart LR
    Q["Posting requirements<br/>weights 1 to 3"] --> M["Cosine similarity<br/>m × n matrix"]
    S["CV sections"] --> M
    M --> W["× section coefficient"]
    W --> B["Best section per requirement"]
    B --> Z["Weighted average = score"]
```

| Section type | Coefficient | Counts as |
|---|---|---|
| Experience, Project | 1.0 | evidence |
| Certification, Education | 0.8 | |
| Summary | 0.7 | |
| Skills | 0.6 | claim |

So a list of keywords cannot replace real experience, and a matching experience is found even when it uses different words. The employer sees the whole matrix, so every ranking can be explained. There is no vector database: the matrix is tiny and NumPy is enough.

### Architecture

A single process, server-rendered, with no JavaScript framework and no build step.

```mermaid
flowchart LR
    U(["Candidate / Employer"]) -->|HTML forms| W["web<br/>FastAPI + Jinja2"]
    CLI(["bench CLI"]) --> P
    W --> P["pipeline<br/>shared flow"]
    P --> IN["ingest<br/>PDF, sections, contact"]
    P --> SC["scoring<br/>embeddings, filters, matrix"]
    P --> LM["llm<br/>top-k summaries"]
    P --> PR["privacy<br/>retention"]
    P --> GR["green<br/>stage tracker, counters"]
    SC --> E5["multilingual-e5-small<br/>loaded once at start-up"]
    LM -->|HTTP, localhost| O["Ollama<br/>qwen2.5:3b"]
    P --> DB[("SQLite")]
    GR --> CC["CodeCarbon"]
```

The benchmark and the web app run the **same pipeline code**, so what is measured is what is demonstrated.

## Privacy by design

The project follows the principles of KVKK, the Turkish data protection law.

```mermaid
stateDiagram-v2
    state "Decision record only" as Decision
    [*] --> Draft: upload
    Draft --> Ranked: confirm and pass filters
    Draft --> Decision: fail a hard filter
    Draft --> Deleted: 24 h expiry or posting closed
    Ranked --> Shortlisted: employer shortlists
    Ranked --> Decision: posting closed, not selected
    Shortlisted --> Deleted: finalized or 30 days after closing
    Decision --> Deleted: 30 days
    Deleted --> [*]
```

- **Blind screening:** name, e-mail and phone live in a separate table and appear to the employer only after shortlisting.
- **Data minimisation:** no photo, age, gender or marital status is extracted.
- **Explainable rejection:** every elimination leaves a reason code, so the candidate can object. Unknown information never eliminates anyone.
- **Reference-counted deletion:** when a candidate has no application left, the profile, sections and contact data are removed, including the cache.
- **Clean logs:** only ids and the first 8 characters of the keyed hash.

## Quick start

**Requirements:** Python 3.13, an NVIDIA GPU with a CUDA build of PyTorch already installed, and [Ollama](https://ollama.com). Developed and measured on Windows 11 with `torch 2.6.0+cu124`.

```powershell
# 1. Virtual environment that reuses the system-wide CUDA torch
python -m venv --system-site-packages .venv
.venv/Scripts/python -m pip install -e .

# 2. Settings: then set HASH_SECRET and EMPLOYER_TOKEN in .env to random values
Copy-Item .env.example .env
.venv/Scripts/python -c "import secrets; print(secrets.token_hex(32))"

# 3. Download the embedding model and the LLM once
.venv/Scripts/python -c "from huggingface_hub import snapshot_download; snapshot_download('intfloat/multilingual-e5-small')"
ollama pull qwen2.5:3b

# 4. Load three demo postings and run
.venv/Scripts/python -m app.seed
.venv/Scripts/python -m uvicorn app.main:app
```

`torch` is deliberately absent from the dependency list; do not reinstall it. If Ollama is not running, the app keeps working and only the summaries stay empty.

| Page | URL |
|---|---|
| Candidate: open postings | http://127.0.0.1:8000/ |
| Employer: sign in with `EMPLOYER_TOKEN` | http://127.0.0.1:8000/employer/login |
| Green panel: counters, benchmark, page weight, retention | http://127.0.0.1:8000/green |

The interface is in Turkish.

### Try the ranking

[`docs/demo/`](docs/demo) has five fictional CVs. Upload them to the **Backend Developer** posting:

| CV | What it shows | Result |
|---|---|---|
| `demo-cv.pdf` | a solid backend developer | 1st (0.855) |
| `demo-cv-paraphrase.pdf` | never says "REST", "API", "backend" or "database" | 2nd (0.840): matched by meaning |
| `demo-cv-frontend.pdf` | partial fit | 3rd (0.818) |
| `demo-cv-keywords.pdf` | marketing experience, technical keywords under Skills | 4th (0.780) |
| `demo-cv-junior.pdf` | under the 2-year minimum | eliminated, with a reason |

Experience is counted up to today for open-ended dates, so the junior CV stops being eliminated once it passes two years.

## Benchmark and methodology

Put the [Kaggle Resume Dataset](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset) (`snehaanbhawal/resume-dataset`, 2,484 CVs) under `data/raw/`, keeping its `Resume/Resume.csv` and `data/data/<CATEGORY>/<ID>.pdf` layout. `data/` is not tracked by git.

```powershell
.venv/Scripts/python -m bench dataset-stats                     # check the dataset
.venv/Scripts/python -m bench idle --seconds 120                # idle power
.venv/Scripts/python -m bench run --pipeline green --n 300
.venv/Scripts/python -m bench run --pipeline baseline --n 300
.venv/Scripts/python -m bench compare                           # report.md and report.json
```

- **Meter:** CodeCarbon (`tracking_mode="machine"`), one task per pipeline stage.
- **Sources:** CPU from the Windows energy meter (RAPL), GPU from NVML, RAM as a fixed 10 W estimate.
- **Net energy:** idle power × duration is subtracted; gross values are reported too.
- **Fairness:** same CVs, order, LLM settings and machine; green and baseline runs alternate.
- **Hardware:** Intel Core i5-11400H, RTX 3050 Ti Laptop GPU (4 GB).

**Robustness checks** on Scenario A:

| Check | Effect on the result |
|---|---|
| Any measured idle power, 39 to 44 W | net energy difference stays between −67.6% and −68.1% |
| GPU energy missed between stages (cross-checked with `nvidia-smi`) | gross difference moves from −66.7% to −65.9% |
| Thermal throttling during some runs | duration and gross energy vary a lot, net energy stays within about ±6% |

Full reports: [Scenario A evaluation](docs/plans/T-17-evaluation.md) · [report](docs/plans/T-17-report.md) · [default scenario evaluation](docs/plans/K1-evaluation.md) · [report](docs/plans/K1-report.md) (written in Turkish).

## Limitations

- **One laptop.** The numbers do not transfer directly to other hardware.
- **Active storage is higher before retention:** +26% in Scenario A, because embeddings are stored. The saving appears once retention runs.
- **Small baseline model** (`qwen2.5:3b`). Part of the quality advantage may come from its weak discrimination.
- **Thermal conditions were not constant** during Scenario A.
- **The default scenario was measured at N=50 only,** not at N=300.
- **RAM energy is an estimate,** and embodied carbon is left out of the SCI figures.
- **Anonymised, English dataset.** Contact extraction and Turkish headings are covered by synthetic tests only. Language and location filters are off in the benchmark.
- **Parse cache visibility:** anyone holding the exact same PDF sees the previously confirmed profile in the preview, a consequence of hash-based caching.
- **Demo-grade authentication:** the employer area is protected by a single token.

## Tests

```powershell
.venv/Scripts/python -m pytest -q
```

1,075 tests; no GPU and no Ollama required, since embedding and LLM calls are mocked.

## Project layout

```
app/
  web/        routes, templates, one CSS file
  pipeline/   the flow shared by the web app and the benchmark
  ingest/     PDF text, sections, dates, contact data
  scoring/    embeddings, hard filters, score matrix
  llm/        Ollama client and prompts
  privacy/    retention rules (the only place that deletes)
  green/      stage tracker, counters, page weight
bench/        dataset sampling, baseline and green runners, quality metrics, report
tests/
docs/         SPEC, tasks, demo CVs, plans and measurement reports
```

**Design documents:** [specification](docs/SPEC.md) · [tasks and acceptance criteria](docs/TASKS.md) · [plans and measurements](docs/plans)

---

<div align="center">
<sub>CENG 471 Green Software course project</sub>
</div>
