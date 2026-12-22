[![PakLegalBench — Can the system find the right statute?](docs/spotlight/cover.png)](https://hammadshakeelai.github.io/paklegalbench/)

![Python · BM25 · Information retrieval](docs/spotlight/badges.svg)

# PakLegalBench

Compare keyword retrieval, hybrid search and exact citation matching against questions about Pakistani statutes. The benchmark separates finding the right provision from generating an answer.

**[Read the research report](https://hammadshakeelai.github.io/paklegalbench/)** · [Local setup](#local-setup) · [Architecture](#architecture) · [Full guide](GUIDE.md)

[![The published research report and its retrieval results.](docs/spotlight/preview.png)](https://hammadshakeelai.github.io/paklegalbench/)

_The published research report and its retrieval results._

## What changed at rank one

On the repository’s 27-item adversarial set, BM25 and hybrid search each report **23 of 27** correct first results. Adding exact matching raises that to **26 of 27**. All three report full recall at five. The difference is where the relevant text appears.

| Retrieval configuration | Recall at 1 | Recall at 5 |
|---|---:|---:|
| BM25 | 85.19% | 100% |
| Hybrid | 85.19% | 100% |
| Hybrid with exact matching | 96.30% | 100% |

[Inspect the evaluation set](adversarial.jsonl) · [Read the scoring code](eval.py)

> These are reported results on a small, targeted set. They do not establish legal accuracy or currency. Check the underlying statute, jurisdiction and version before relying on a citation.

## Local setup

Use a Python environment with the development requirements. The command below runs the core evaluation. Additional English and Urdu evaluations are in the guide.

```sh
python -m pip install -r requirements-dev.txt
python eval.py
```

<details>
<summary>Run a project check</summary>

```sh
python -m pytest tests/ -q
```

</details>

## Architecture

```mermaid
flowchart LR
    A["Query"] --> B["Candidate retrieval"]
    C["Citation matching"] --> D["Ranked provisions"]
    B --> E[BM25]
    E --> C
    B --> F[Dense search]
    F --> C
    style B fill:#9bd6ca,color:#102032,stroke:#516172
```

| Follow the implementation | Source |
|---|---|
| Evaluation cases | [`adversarial.jsonl`](adversarial.jsonl) |
| Retrieval index | [`index.py`](index.py) |
| Scoring | [`eval.py`](eval.py) |

---

[Full technical guide](GUIDE.md) · [License](LICENSE)
