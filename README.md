# Intelligent Real Estate Search — IDX Exchange

A full-stack natural language processing (NLP) prototype for intelligent real estate listing search, developed during a 12-week NLP engineering internship at IDX Exchange.

The system allows users to search property listings in ordinary language, converts explicit requirements into structured filters, ranks listings using semantic embeddings or keyword matching, and provides concise, source-grounded summaries. Additional NLP tools extract listing attributes, classify query intent, identify unsupported requests, and screen advertising text for potentially problematic language.

**Author:** Henry Radovich · **Project:** NLP Engineering Internship · **Status:** Integrated prototype

**Hosted demo:** [Real Estate NLP Demo](https://real-estate-nlp-demo.onrender.com/) — access may require authorization. Deployment was reported working; current uptime is not guaranteed.

## Contents

- [Project motivation](#project-motivation)
- [Features](#features)
- [System architecture](#system-architecture)
- [Technology stack](#technology-stack)
- [Project structure](#project-structure)
- [Data and artifacts](#data-and-artifacts)
- [Getting started](#getting-started)
- [Using the API](#using-the-api)
- [Web demonstration](#web-demonstration)
- [Evaluation and results](#evaluation-and-results)
- [Testing and reproducibility](#testing-and-reproducibility)
- [Deployment](#deployment)
- [Troubleshooting](#troubleshooting)
- [Limitations and responsible use](#limitations-and-responsible-use)
- [Future work](#future-work)
- [Project documentation and contributions](#project-documentation-and-contributions)

## Project motivation

Traditional real estate search interfaces rely on manually selected filters and exact keywords. However, users often express more complex preferences, such as "three-bedroom homes under $900k in Irvine with a pool" or "homes with an airy living space."

An effective search system needs to distinguish explicit constraints (price, city, bedroom count) from preferences that may be expressed through synonyms and paraphrases. MLS remarks also contain abbreviations, inconsistent formatting, measurements, marketing language, and incomplete information.

This project investigates how domain-specific rules, lightweight machine learning, and semantic retrieval can work together to:

- Reduce the effort required to formulate property searches.
- Preserve structured constraints while matching natural-language preferences.
- Convert unstructured listing descriptions into searchable signals.
- Make search results easier to review through concise summaries.
- Identify requests that cannot be reliably answered with the available data.
- Support human review of potentially discriminatory listing descriptions.

These are product objectives. Business conversion, user satisfaction, and reviewer workload improvements have not yet been established experimentally.

## Features

| Component | Capability |
| --- | --- |
| Real estate taxonomy | Domain vocabulary, canonical terms and aliases for listing features |
| Text normalization | Unicode and HTML cleanup, MLS abbreviation expansion, price and measurement normalization |
| Entity extraction | Regex-based detection of beds, baths, price, square footage and amenities |
| Natural-language query parsing | Structured filters, ranges, min/max constraints, negation and schema validation |
| Safe SQL generation | Parameterized values and controlled SQL identifiers |
| Semantic retrieval | 384-dimensional MiniLM embeddings and exact cosine similarity using FAISS |
| Keyword retrieval | BM25 baseline for lexical and exact-term matching |
| Listing signal extraction | Amenities, condition, financing, location and structured fields |
| Query intent classification | Browsing, researching and high-intent inquiry, with confidence scores |
| Listing summarization | Extractive summaries and metadata-enriched listing cards |
| Answerability | Pre-query validation and post-query checks for unsupported or empty results |
| Fair Housing screening | Pattern-based error, warning and informational findings for human review |
| REST API | Typed requests/responses, caching, rate limiting, logging and OpenAPI |
| Web interface | Side-by-side retrieval comparison, listing detail, summaries and session metrics |

## System architecture

```mermaid
flowchart TD
    subgraph Offline["Offline preparation"]
        DB[(MySQL / MLS snapshot)] --> ETL[Sampling and profiling]
        ETL --> CSV[Versioned listing CSV]
        ETL --> CLEAN[Text normalization]
        CLEAN --> TAX[Taxonomy and aliases]
        CLEAN --> SIGNAL[Entity and signal extraction]
        CSV --> EMB[MiniLM embeddings]
        EMB --> FAISS[(FAISS index + ID metadata)]
        LAB[Labeled queries] --> TRAIN[TF-IDF + logistic regression]
        TRAIN --> MODEL[Saved intent model]
    end
    subgraph Online["Online application"]
        USER[User] --> UI[Streamlit web app]
        UI --> API[FastAPI]
        API --> CHECK[Answerability and schema validation]
        CHECK --> PARSE[Query parser]
        API --> INTENT[Intent classification]
        PARSE --> RANK[FAISS or BM25 ranking]
        RANK --> FILTER[Structured filters and top-k]
        FILTER --> API
        API --> DETAIL[Listing details and summaries]
        API --> REVIEW[Compliance screening]
    end
    CSV --> RANK
    CSV --> FILTER
    FAISS --> RANK
    TAX --> PARSE
    MODEL --> INTENT
    TAX --> DETAIL
```

### Search execution

1. The user submits a natural-language query in Streamlit.
2. Answerability checks whether the request concerns supported real estate information.
3. The parser extracts structured constraints and validates them against the available schema.
4. The intent model predicts the language-based query category and reports its confidence.
5. The selected engine ranks the shared listing corpus: MiniLM/FAISS for dense retrieval or BM25 for lexical retrieval.
6. Metadata filters enforce supported constraints, followed by top-k selection. Explicit price sorting may override the retrieval order.
7. The API returns listing scores and metadata. The UI requests summaries and details separately.
8. The demonstration records session-level search timings, result counts, errors and optional feedback.

**Important architectural distinction:** the query parser can generate safe SQL for the MLS database, but the integrated Week 10/11 search service uses a versioned CSV and an offline FAISS index. It applies metadata filters to retrieved records rather than executing the generated SQL on every search. The Streamlit application calls the API; it does not connect directly to MySQL.

### Retrieval algorithms

The semantic engine uses `sentence-transformers/all-MiniLM-L6-v2` to represent listing remarks and queries as 384-dimensional vectors. After L2 normalization, inner product equals cosine similarity:

```text
similarity(q, d) = (q · d) / (||q|| × ||d||)
```

FAISS `IndexFlatIP` provides exact inner-product retrieval. This avoids approximation-related recall loss for the 10,000-listing benchmark. BM25 provides a reference lexical ranking based on term frequency, inverse document frequency and document length normalization. Both engines operate over the same corpus and filters; their raw scores are not directly comparable.

The existing filter implementation ranks the entire corpus when constraints are present before applying metadata filters. This preserves candidate coverage at the cost of extra computation. A literal amenity filter can still eliminate otherwise semantically relevant paraphrases.

## Technology stack

| Layer | Technologies |
| --- | --- |
| Languages and data | Python, SQL, JSON, JSONL, CSV |
| Database | MySQL 8.0, MySQL Connector/Python |
| Processing | pandas, NumPy, regular expressions, NLTK |
| Embeddings | Sentence Transformers, PyTorch, all-MiniLM-L6-v2 |
| Retrieval | FAISS, BM25 |
| Classification | scikit-learn, TF-IDF, logistic regression, joblib |
| Backend | FastAPI, Pydantic, Uvicorn |
| Frontend | Streamlit, requests |
| Evaluation | pytest, pytest-cov, Jupyter notebooks, ROUGE-L |
| Deployment | Docker, Docker Compose, Render |
| Version control | Git, GitHub |

## Project structure

The representative layout below combines the archived modules with the latest documented integration. Generated assets may be excluded from Git, and exact filenames can differ in the final working checkout.

```text
nlp-internship/
├── scripts/
│   ├── data_loading.py                 # MLS sample extraction
│   ├── taxonomy_builder.py             # Vocabulary generation
│   ├── text_cleaning.py               # Normalization
│   ├── entity_extractor.py             # Regex and taxonomy entities
│   ├── query_parser.py                 # Filters, SQL, schema validation
│   ├── semantic_search.py              # Embeddings and retrieval
│   ├── build_search_index.py           # Persist offline FAISS index
│   ├── evaluate_search.py              # Search quality and latency
│   ├── signal_extractor.py             # Listing-level signals
│   ├── evaluate_signals.py             # Signal evaluation
│   ├── query_intent_classifier.py      # Intent model
│   ├── listing_summarizer.py           # Extractive summaries
│   ├── answerability_checker.py        # Pre/post-query checks
│   ├── check_answerability.py
│   ├── compliance_checker.py           # Advertising screening
│   └── evaluate_compliance.py
├── api/                                # FastAPI routes, schemas and services
│   └── main.py
├── demo/                               # Streamlit app and API client
│   ├── app.py
│   ├── api_client.py
│   ├── workflow.py
│   └── requirements.txt
├── data/
│   ├── schema.json
│   ├── models/
│   │   └── intent_classifier.joblib
│   └── processed/
│       ├── taxonomy.json
│       ├── listing_sample.csv
│       ├── listing_sample_10k.csv
│       └── search_index/
│           ├── listings.faiss
│           └── listings.json
├── tests/
├── tools/
│   ├── week10_preflight.py
│   ├── week11_smoke.py
│   ├── week12_coverage.sh
│   └── week12_benchmark.py
├── docs/
├── reports/
├── requirements-week10.txt
├── Dockerfile.week10
├── Dockerfile.week11
├── docker-compose.week10.yml
├── docker-compose.week11.yml
└── README.md
```

Exploration and evaluation notebooks document the individual project stages. The full listing database, generated records, index metadata, and trained model are not automatically part of a public distribution.

## Data and artifacts

### Source data

The project uses an authorized MLS snapshot from the MySQL database `real_estate`, table `rets_property`. Three distinct data scopes were used:

| Scope | Size | Purpose |
| --- | ---: | --- |
| Initial sample | 1,000 listings | Taxonomy, cleaning, extraction and exploration |
| Retrieval corpus | 10,000 distinct listing IDs | FAISS, BM25, latency, integration and screening |
| Full signal run | 55,209 distinct listing IDs | Offline listing-level signal extraction |

The retrieval index contains 10,000 listings, not all 55,209 extracted signal records.

### MLS field mapping

| Source column | Normalized field | Description |
| --- | --- | --- |
| `L_ListingID` | `listing_id` | Unique listing identifier |
| `L_Address` | `address` | Property address |
| `L_City` | `city` | City |
| `L_Keyword2` | `beds` / `bedrooms` | Bedroom count |
| `LM_Dec_3` | `baths` / `bathrooms` | Bathroom count |
| `L_SystemPrice` | `price` | Listing price |
| `L_Remarks` | `remarks` | Original listing description |

Raw remarks are preserved for traceability. Cleaned text supports downstream extraction; missing source values should remain missing rather than be invented.

### Required runtime assets

| Path | Purpose |
| --- | --- |
| `data/schema.json` | Valid fields, values and supported cities |
| `data/processed/taxonomy.json` | Canonical vocabulary and aliases |
| `data/processed/listing_sample_10k.csv` | Metadata and listing remarks |
| `data/processed/search_index/listings.faiss` | Dense vector index |
| `data/processed/search_index/listings.json` | Index ID mapping and model metadata |
| `data/models/intent_classifier.joblib` | Trained query intent classifier |

The CSV and FAISS metadata must contain the same distinct listing IDs. The encoding model and vector dimension must match the saved index. The intent artifact must be trusted and compatible with the installed scikit-learn environment. Earlier archive layouts used `search_index_10k/` and `models/intent_classifier.joblib`; set the paths to match the actual checkout.

**Data availability:** Obtain permission before accessing or distributing MLS records, descriptions, addresses, indexes, labeled data, or generated artifacts. Use an approved private asset store or a synthetic corpus for public demonstrations. FAISS metadata can contain original remarks. Do not commit raw datasets or secrets to an unauthorized repository.

## Getting started

### 1. Prerequisites

- Git and Python with an environment compatible with the project's pinned native ML dependencies.
- Access to the repository and approved runtime assets.
- Docker Desktop or Docker Engine with Compose for the containerized setup.
- MySQL 8.0 only if regenerating data from the database.

Use the exact Python and library versions from a working deployment when restoring a saved model. Python 3.12 is a reasonable troubleshooting environment for native library compatibility, but do not change versions without checking the dependency pins and retraining incompatible model artifacts.

### 2. Clone and install

Use the actual repository URL from GitHub; the remote URL is not embedded in this document.

```bash
git clone <YOUR_REPOSITORY_URL>
cd nlp-internship

python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-week10.txt -r demo/requirements.txt
```

On Windows PowerShell, activate the environment with `venv\Scripts\Activate.ps1` and use equivalent environment-variable syntax for the commands below.

### 3. Prepare the data (optional for existing assets)

If approved CSV, schema, taxonomy, index and model files are already present, skip database extraction and proceed to preflight.

Start the project's MySQL service using its original database Compose configuration:

```bash
docker compose up -d mysql
docker compose ps
docker compose exec mysql mysql -u root -p real_estate
```

After obtaining an authorized SQL export, import it into the designated local database. For example, copy the dump to the container, then invoke the MySQL client's interactive password prompt:

```bash
docker compose cp /path/to/approved_export.sql mysql:/tmp/approved_export.sql
docker compose exec mysql mysql -u root -p real_estate
```

At the MySQL prompt:

```sql
SOURCE /tmp/approved_export.sql;
SHOW TABLES;
SELECT COUNT(*) FROM rets_property;
```

Confirm the dump targets the intended database before importing. Remove the temporary dump when no longer needed. Never reset or delete database volumes merely to resolve a connection error.

The Week 1 loader extracts a sample of listings with substantive remarks. A representative sampling query is:

```sql
SELECT L_ListingID,
       L_Address,
       L_City,
       L_Keyword2 AS beds,
       LM_Dec_3 AS baths,
       L_SystemPrice AS price,
       L_Remarks AS remarks
FROM rets_property
WHERE L_Remarks IS NOT NULL
  AND LENGTH(L_Remarks) > 50
ORDER BY RAND()
LIMIT 1000;
```

For the 10k corpus, export 10,000 distinct valid IDs, use a documented deduplication policy, and persist the result as `data/processed/listing_sample_10k.csv`. Random sorting is suitable for the prototype but inefficient on much larger databases. Keep a reproducible, versioned snapshot.

Run the corresponding scripts and review the saved artifact schemas before proceeding:

```bash
python scripts/data_loading.py
python scripts/taxonomy_builder.py
```

For a new corpus, also regenerate the schema, any corpus-dependent lookup tables and the index. Train the intent classifier from the project's labeled query dataset using the training script present in your checkout. The saved classifier is required by the intent endpoint.

### 4. Configure runtime assets

Run from the repository root in the activated backend environment:

```bash
export NLP_PROJECT_ROOT="$PWD"
export NLP_TAXONOMY_PATH=data/processed/taxonomy.json
export NLP_SCHEMA_PATH=data/schema.json
export NLP_LISTINGS_CSV=data/processed/listing_sample_10k.csv
export NLP_FAISS_INDEX=data/processed/search_index
export NLP_INTENT_MODEL=data/models/intent_classifier.joblib

export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

python tools/week10_preflight.py
```

If the FAISS index is absent or built from the wrong corpus, back up the old artifacts and rebuild offline:

```bash
python scripts/build_search_index.py \
  --csv data/processed/listing_sample_10k.csv \
  --output data/processed/search_index

python tools/week10_preflight.py
```

Building the index requires the embedding model and can take several minutes on CPU. The API does not regenerate the index automatically at startup. Expected preflight conditions are that all required assets exist and that CSV/index ID alignment is true.

### 5. Launch FastAPI

```bash
python -m uvicorn api.main:app \
  --host 127.0.0.1 --port 8000 --workers 1
```

Visit [Swagger UI](http://127.0.0.1:8000/docs) or [ReDoc](http://127.0.0.1:8000/redoc). The live OpenAPI specification is available at `/openapi.json`.

### 6. Launch Streamlit

In a separate activated terminal:

```bash
export NLP_API_URL=http://127.0.0.1:8000

streamlit run demo/app.py \
  --server.address 127.0.0.1 --server.port 8501
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501). If API-key authentication is configured, supply the same `NLP_API_KEY` to both processes through an approved secret mechanism.

## Using the API

The backend uses Pydantic to validate request bodies and returns JSON. The archived implementation has 13 application routes, including the following public-facing capabilities. The live OpenAPI schema is authoritative if the implementation changes.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Process liveness |
| GET | `/ready` | Artifact availability |
| GET | `/capabilities` | Available NLP services, cache and index status |
| POST | `/parse-query` | Extract and validate structured filters |
| POST | `/answerability` | Assess whether a request can be supported |
| POST | `/classify-intent` | Intent label, probabilities and confidence |
| POST | `/search` | Semantic or BM25 retrieval with filters |
| GET | `/listings/{listing_id}` | Retrieve listing metadata |
| POST | `/extract-entities` | Extract numeric entities and amenities from text |
| POST | `/extract-signals` | Extract structured and free-text listing signals |
| POST | `/summarize` | Generate a source-grounded summary |
| POST | `/check-compliance` | Screen text for review |
| POST | `/listing-submission-preview` | Preview screening workflow without publishing |

### Search example

```bash
curl -sS http://127.0.0.1:8000/search \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: ${NLP_API_KEY:-}" \
  -d '{"query":"3-bedroom homes in Irvine under 900k with pool","top_k":5,"engine":"semantic"}'
```

Change `engine` to `bm25` to compare lexical ranking. `top_k` accepts 1–50 at the API level; the demo offers 1–10.

The response contains the query, engine, parsed filters, results, returned count, answerability and message. Each item contains its listing ID, retrieval score, metadata and remarks if available. Address details and summaries can be requested through their respective endpoints. Returned count is limited by top-k and is not the total number of matching records.

### Query parser and safe SQL

```bash
curl -sS http://127.0.0.1:8000/parse-query \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: ${NLP_API_KEY:-}" \
  -d '{"query":"3 bed under 700k in Irvine"}'
```

Conceptually, the request maps to a city constraint, exact bedroom count and maximum price:

```json
{"city":"Irvine","bedrooms":3,"price_max":700000}
```

Example parameterized SQL (illustrative, predicate ordering may differ):

```sql
SELECT *
FROM rets_property
WHERE L_City = %s
  AND L_Keyword2 = %s
  AND L_SystemPrice <= %s;
```

Bound parameters: `["Irvine", 3, 700000]`. User text must not be concatenated into SQL. Unsupported requests, unknown cities and invalid or contradictory constraints should be handled explicitly rather than silently discarded.

### Entity extraction example

```bash
curl -sS http://127.0.0.1:8000/extract-entities \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: ${NLP_API_KEY:-}" \
  -d '{"text":"Updated 3-bedroom, 2-bathroom home with a pool and 2,000 square feet."}'
```

### Intent classification example

```bash
curl -sS http://127.0.0.1:8000/classify-intent \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: ${NLP_API_KEY:-}" \
  -d '{"query":"homes available for open houses this weekend"}'
```

Labels are `browsing`, `researching`, and `high_intent_inquiry`. The classifier uses the wording of the query, not behavioral or CRM data. Confidence is model confidence, not a probability that someone will buy a house.

### API operations

- In-memory cache: default TTL 60 seconds, maximum 512 entries per process in the archived implementation.
- Rate limit: default 10 requests per second per IP, per process.
- `X-Request-ID` supports tracing; `X-Cache` reports HIT/MISS on cached routes.
- HTTP 401: authentication failure; 404: listing not found; 422: invalid request; 429: request limit reached; 503: service asset missing or incompatible.
- Export the actual schema for integration documentation:

```bash
mkdir -p docs
curl -fsS http://127.0.0.1:8000/openapi.json -o docs/openapi.json
```

## Web demonstration

The Streamlit demo illustrates the complete search journey:

- Natural-language input and answerability status.
- Structured filters and predicted intent.
- Side-by-side semantic and BM25 results using the same corpus.
- Summaries and full listing details, subject to authorized access and screening.
- NLP inspection tools.
- Session metrics, cache measurements, result overlap and optional useful/not-useful feedback.

Suggested demonstration inputs:

| Query | Capability |
| --- | --- |
| 3-bedroom homes in Irvine under 900k with pool | Combined numeric, city and amenity filters |
| Homes with an airy living space | Semantic concept matching |
| Homes with natural light | Lexical versus dense comparison |
| Show me homes in Atlantis | Unknown-location handling |
| Show pending homes in Irvine | Unsupported status handling if absent from schema |
| What is the weather tomorrow? | Out-of-domain answerability |

Examples are test inputs, not guaranteed matches. The dashboard's nonempty-result rate is a weak satisfaction proxy, not a conversion metric. Jaccard overlap measures agreement between result sets, not their quality.

## Evaluation and results

Results below are historical measurements from the 12-week development and evaluation records. They are not a fresh run of the currently deployed version.

### Component results

| Week | Component | Reported result | Evaluation scope |
| --- | --- | --- | --- |
| 1 | Taxonomy | 200 terms, 9 categories; 99.1% match coverage | 1,000 source listings; coverage is not accuracy |
| 2 | Cleaning | 60 abbreviation mappings; 828 rows changed | 1,000 listings; change count is not correctness |
| 3 | Entity extraction | Precision 92.43%, recall 87.98%, F1 90.15% | 250 silver-labeled examples |
| 4 | Query parsing | 64/64 exact matches (100%) | Tuned development queries |
| 5 | Semantic retrieval | 10.848 ms mean; 11.397 ms p95 | 10k listings; 100 warm timed searches |
| 6 | Listing signals | Initial micro F1 58.89%; 55,209 IDs processed | 200 AI-reviewed references |
| 6 | Amenity improvement | F1 58.41% → 85.22% | Same reference set; provisional |
| 7 | Query intent | Accuracy 72.92% → 91.67%; macro F1 90.48% | 96 template-group-disjoint synthetic held-out queries |
| 8 | Summarization | Extractive ROUGE-L F1 0.4091; enriched 0.5574 | 100 silver references, approximate Porter/LCS scoring |
| 8 | Summary completeness | 91.1% | 1,000 cards; presence, not factual accuracy |
| 9 | Compliance screening | Precision, recall and F1 1.00 | 111 synthetic development fixtures |
| 9 | Real listing screening | 288 flagged (2.88%) | 10,000 listings; no independent violation labels |
| 10 | REST API | 13 application routes | Archived API implementation |
| 11 | Live integration | 4/4 search requests successful | Two allowed queries; one blocked query |
| 12 | Archived API/UI tests | 17 passed; 62.18% statements; 38.73% branches | Week 10/11 archives only, not the full current repo |

### Entity extraction: per-label results

| Entity | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| AMENITY | 97.25% | 89.71% | 93.33% |
| BEDROOMS | 80.95% | 77.78% | 79.33% |
| BATHROOMS | 64.57% | 81.19% | 71.93% |
| PRICE | 19.05% | 100.00% | 32.00% |
| SQFT | 100.00% | 86.99% | 93.04% |
| Overall | 92.43% | 87.98% | 90.15% |

The overall F1 exceeds the 85% project target on silver labels, but price detection remains weak and requires contextual disambiguation. The entity evaluation uses spans; repeated amenities with distinct occurrences may be labeled separately.

### Search benchmark: 10,000 listings

The final standalone benchmark used 10 warmups and 100 timed queries per engine, retrieving top-10 results from 10,000 distinct real listing IDs.

| Latency (milliseconds) | Semantic / FAISS | BM25 |
| --- | ---: | ---: |
| Mean | 10.848 | 14.686 |
| p50 | 11.001 | 14.868 |
| p95 | 11.397 | 18.352 |
| p99 | 11.612 | 20.089 |
| Maximum | 12.048 | 20.676 |

Both engines met the 100 ms mean and p95 target in this warm standalone test. The semantic model took 8.844 seconds to load; embeddings and FAISS construction took 136.25 seconds, while BM25 construction took 1.054 seconds. These startup costs are excluded from search latency.

The relevance exercise contained 50 query/listing pairs. It was not an independently labeled, fully pooled comparison of both engines; the latency result does not prove superior relevance.

### Listing signal quality

| Category | Initial precision | Initial recall | Initial F1 |
| --- | ---: | ---: | ---: |
| Amenities | 67.02% | 51.77% | 58.41% |
| Condition | 79.06% | 56.98% | 66.23% |
| Financing | 100.00% | 100.00% | 100.00% |
| Location | 64.88% | 45.70% | 53.63% |
| Micro overall | 68.41% | 51.69% | 58.89% |

Initial macro F1 was 69.57%, and the micro F1 target of 75% was not met. Financing had only five positive examples. The tuned amenity result (85.22% F1) does not establish that overall signal F1 reached the target. Structured fields matched the original MLS columns in all 37 matched evaluation records; this measures field preservation, not independent MLS accuracy. The free-text references were AI-reviewed rather than independently human-adjudicated.

### API and cloud performance

| Environment | Semantic | BM25 | Context |
| --- | ---: | ---: | --- |
| Local standalone mean | 10.848 ms | 14.686 ms | 100 warm searches per engine |
| Local HTTP mean | 491.51 ms | 106.35 ms | Two cache misses per engine |
| Local HTTP p95 | 503.48 ms | 144.19 ms | Very small smoke sample |
| Render semantic | 13,626 ms | Not measured here | One observed request; warm/cold state unknown |

Across the local smoke test, two allowed journeys averaged 1,255.28 ms; one blocked request took 150.82 ms. The journey metric excludes later summary/detail calls. HTTP round-trip and standalone engine latencies measure different scopes. More representative cloud profiling is required before claiming a production latency target.

### Compliance and summary evaluation notes

Real-data screening returned 9,712 unflagged listings, 287 requiring review, and one blocked preview, with 366 findings. These are checker outputs, not verified legal violations. The synthetic screening score cannot establish the checker has no false negatives in production.

ROUGE-L measures longest-common-subsequence overlap with reference summaries. Silver-reference results exceeded the 0.4 project target, but human evaluation of accuracy, usefulness, omissions and faithfulness remains an important next step.

## Testing and reproducibility

Run from the repository root using the same virtual environment used to start the application:

```bash
python -m pip install pytest pytest-cov
python -m pytest tests/ -v
```

Use the Week 12 helper to collect statement and branch coverage:

```bash
bash tools/week12_coverage.sh
```

The target is at least 70% line/statement coverage. The archived API/UI run covered 508 of 817 statements (62.18%) and 79 of 204 branches (38.73%); it excluded earlier NLP scripts and later deployment changes. The current full-repository coverage is unmeasured.

Run the search benchmark and live API smoke test separately:

```bash
mkdir -p reports

python scripts/evaluate_search.py

# With the local backend running:
python tools/week11_smoke.py \
  --top-k 3 --report reports/week12_local_smoke.json

python tools/week12_benchmark.py \
  --base-url http://127.0.0.1:8000 \
  --report reports/week12_local_benchmark.json
```

For reproducible reports, record the code commit, data snapshot and ID count, artifact hashes, Python and dependency versions, hardware, query count, cache status, warmup policy and latency scope. Separate cold start, warm cache misses and cache hits. Do not compare synthetic, silver and independently judged evaluation sets as if they were equivalent.

## Deployment

### Local Docker Compose

Use the existing working Week 10 and Week 11 Compose files, not a replacement of the original MySQL configuration. Create `.env.week10` from the example if it is missing, then configure approved assets and secrets. Verify any static environment overrides in the Compose files.

```bash
cp -n .env.week10.example .env.week10

docker compose -f docker-compose.week10.yml \
  -f docker-compose.week11.yml config --quiet

docker compose -f docker-compose.week10.yml \
  -f docker-compose.week11.yml up --build -d

docker compose -f docker-compose.week10.yml \
  -f docker-compose.week11.yml ps
```

API: `http://127.0.0.1:8000` · Frontend: `http://127.0.0.1:8501`. The UI uses the Docker service hostname internally (for example `http://nlp-api:8000`).

### Render

The reported deployment uses a native Python backend and a separate Streamlit frontend. The backend required a higher-memory compute plan after resource failures. The exact current service configuration and infrastructure allocation must be confirmed in the hosting dashboard.

| Setting | API service | Frontend service |
| --- | --- | --- |
| Build command | `pip install -r requirements-week10.txt` | `pip install -r demo/requirements.txt` |
| Start command | `python -m uvicorn api.main:app --host 0.0.0.0 --port $PORT --workers 1` | `streamlit run demo/app.py --server.address 0.0.0.0 --server.port $PORT --server.headless true` |
| Required assets | CSV, schema, taxonomy, FAISS index, intent model | UI code and API configuration |
| API connection | Private or approved authenticated endpoint | `NLP_API_URL` points to the actual backend |
| Secrets | `NLP_API_KEY` | Matching `NLP_API_KEY`, `DEMO_ACCESS_PASSWORD` |

For internal HTTP, the trusted-host patch must be configured with `NLP_INTERNAL_API_HOST` matching the approved backend hostname. External remote traffic should use HTTPS. Set the backend asset paths against the real working directory; the native Python deployment used `/opt/render/project/src`, not `/app`. Use a single worker until memory and startup cost have been measured.

Verify startup with preflight, readiness and both search engines. Keep secrets in the deployment platform's environment settings and approved data in private storage. The archived `render.week11.yaml` is a reference frontend Docker blueprint, not a verified export of the live configuration.

## Troubleshooting

| Symptom | Check / action |
| --- | --- |
| `numpy.dtype size changed` | Confirm the active Python and dependency versions; use `python -m pytest` and reinstall compatible NumPy/pandas versions in the venv. |
| MySQL port 3306 already in use | Identify the conflicting listener; stop it only if appropriate, or change the host port and connector config. |
| MySQL authentication failure | Verify credentials, host, port and target server; avoid interactive password prompts combined with stdin SQL redirection. |
| `rets_property` table missing | Ensure the authorized dump was imported into the intended database and inspect `SHOW TABLES`. |
| `ModuleNotFoundError` | Run from the project root using the intended environment and existing script import conventions. |
| `data/schema.json` missing | Restore the approved schema and confirm `NLP_SCHEMA_PATH`. |
| CSV/index mismatch | Rebuild the index from exactly the configured CSV with aligned distinct IDs. |
| HTTP 503 | Inspect each `/ready` asset, `/capabilities`, logs and joblib/index compatibility. A top-level ready value alone is insufficient. |
| `Use HTTPS for a remote API` | Configure an approved HTTPS endpoint or the explicit trusted internal-host configuration. |
| Connection reset/OOM | Check process restarts, memory, model loading and concurrency; size compute and worker count accordingly. |
| Slow first request | Measure model loading, cache misses, ranking/filtering and network time separately before changing models. |
| Missing `.env.week10` | Copy the example if provided; configure the real file privately. |

Useful local diagnostics:

```bash
python -c "import sys; print(sys.executable)"
python tools/week10_preflight.py

curl -sS http://127.0.0.1:8000/ready \
  -H "X-API-Key: ${NLP_API_KEY:-}" | python -m json.tool

curl -sS http://127.0.0.1:8000/capabilities \
  -H "X-API-Key: ${NLP_API_KEY:-}" | python -m json.tool
```

## Limitations and responsible use

- **Evaluation:** Development, synthetic, silver and AI-reviewed labels are not substitutes for independent real-user evaluation. Metrics must be interpreted with their sampling scope.
- **Search:** Hard lexical amenity filters may reject semantic equivalents; schema city coverage is limited by the data. Ranking does not guarantee factual presence of a feature.
- **Extraction:** Ambiguous numeric mentions, contextual negation, spelling variants and neighborhood descriptions can cause errors.
- **Intent:** Categories describe query language only. Do not use these outputs as buyer-conversion probabilities or to determine eligibility or access to housing.
- **Summarization:** Extractive and enriched outputs require source validation; missing information must not be generated as fact.
- **Screening:** Pattern findings are review aids, not legal determinations, and unflagged text is not guaranteed compliant. The submission-preview route does not publish listings. Qualified human review is required before production use.
- **Privacy and security:** Use only authorized listing data, enforce authentication and external HTTPS, redact logs, restrict access to artifacts, and never load untrusted serialized models. The current in-memory cache and rate limiter are per-process, not distributed.
- **Operations:** The deployment is a prototype, with no established production SLA, comprehensive load test, or verified live business impact.

## Future work

| Priority | Improvement | Proposed acceptance criterion |
| --- | --- | --- |
| P0 | Profile startup, retrieval, filter and HTTP timings | At least 100 representative cloud measurements per engine; warm p95 under 1 s as an initial goal |
| P0 | Improve test coverage and release checks | At least 70% coverage on the current full checkout; report branch gaps |
| P0 | Gather independent relevance and screening labels | Blind pooled NDCG@10, precision/recall and false-negative review |
| P1 | Separate hard constraints from soft preferences | Reduced false rejections while preserving filter correctness |
| P1 | Hybrid ranking | Compare lexical, dense and fused ranking on the same judgment set |
| P1 | Improve extraction and intent robustness | Independently adjudicated entity/signal labels and authentic search queries |
| P1 | Improve summary quality | Human ratings for factual consistency and usefulness |
| P2 | Scale retrieval and updates | Approximate-index recall against exact search, filtered retrieval, incremental updates and load testing |
| Before production | Governance and monitoring | Data authorization, privacy/security review, audit and rollback procedures, agreed SLOs |

At 10 million listings, 384-dimensional float32 embeddings alone require approximately 15.36 GB before index overhead and metadata. Scaling would require indexed metadata constraints, evaluation of approximate nearest-neighbor approaches (e.g. HNSW or IVF-PQ), versioned index swaps, incremental ingestion, and concurrency-aware service sizing.

## Project documentation and contributions

### Twelve-week development roadmap

| Week | Workstream |
| --- | --- |
| 1 | Data exploration, taxonomy and labeled queries |
| 2 | Text cleaning, profiling and normalization |
| 3 | Named entity extraction and span evaluation |
| 4 | Query parsing, schema validation and safe SQL |
| 5 | Semantic search, FAISS, BM25 comparison and latency |
| 6 | Full listing signal extraction |
| 7 | Language-based query intent classification |
| 8 | Listing summarization and answerability |
| 9 | Fair Housing advertising-language screening |
| 10 | FastAPI integration |
| 11 | Streamlit demo, comparison dashboard and deployment |
| 12 | Evaluation consolidation, documentation and project defense |

Supporting Week 12 deliverables include the API/data schema reference, final technical report, presentation, metrics CSV, demo/defense guide, release checklist and reproducibility tools. Consult `docs/API_and_Data_Schemas.md`, `docs/Demo_and_Defense.md`, `docs/Release_Checklist.md` and `reports/week12_metrics.csv` if these handoff files have been merged into the repository. Review the current OpenAPI schema for definitive endpoint contracts.

### Contributions

The project work spans MLS preprocessing, rule-based NLP, semantic retrieval, statistical classification, evaluation, REST API and web integration, and Docker/Render deployment troubleshooting. Confirm individual and team attribution before publishing a final contribution statement.

To update project documentation, create a branch, review changes, run the applicable tests, and stage only authorized files. Do not commit environment variables, restricted data or generated model/index artifacts without approval.

### License and acknowledgments

Developed during an NLP engineering internship at IDX Exchange. The project uses open-source Python and ML libraries, each governed by its respective license. The repository's code license and MLS data distribution permissions must be confirmed by the repository owner; no license to redistribute proprietary listings is implied.
