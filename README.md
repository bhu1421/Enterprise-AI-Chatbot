# Atlas Enterprise AI

Atlas is a knowledge assistant for a shared workspace. Upload company policies, handbooks, or other reference documents, then ask questions in plain language and get answers with citations to the source passages. Atlas uses retrieval-augmented generation (RAG) to find relevant text before generating an answer.

**[Open the live Atlas deployment](https://3.110.226.144/)**

Sign in to the demo with username `atlas_user` and password `Atlas@123`.

## What you can do

- **Ask questions and follow up.** Review cited passages and reopen saved chats. Atlas can abstain when the documents don’t support an answer.
- **Manage workspace knowledge.** Administrators can upload or delete PDF, DOCX, TXT, and Markdown files and create member accounts.
- **Give feedback and review metrics.** Members can rate answers and add a note. Administrators can view document status, feedback totals, and guardrail blocks.

## Project architecture

```mermaid
flowchart LR
    Browser[Browser] <-->|Upload setup, chat, and results| API[FastAPI]
    Browser -->|Presigned upload| S3[Private Amazon S3]
    API --> Ingest[Document ingestion]
    S3 -->|Original files| Ingest
    Ingest -->|Passage embeddings| Pinecone[Pinecone]
    API --> Chat[LangGraph RAG workflow]
    Chat -->|Vector search| Pinecone
    Chat -->|Answer generation and evidence checks| Groq[Groq]
    API <-->|Accounts, chats, and feedback| DB[(PostgreSQL)]
```

1. **Index documents.** FastAPI authorizes an upload and gives the browser a temporary S3 URL. After upload, the ingestion code extracts text, splits it into passages, and indexes embeddings with source metadata in Pinecone.
2. **Retrieve and answer.** LangGraph uses recent chat context and retrieves relevant passages. Atlas screens for sensitive data and prompt injection, then checks generated claims against their cited passages. It can abstain when the available evidence is insufficient.

### Code guide

| Area | Where to start |
| --- | --- |
| API, sign-in, and web interface | [FastAPI entry point](app/main.py) · [Authentication](app/auth.py) · [Browser templates](app/templates/) |
| Retrieval and guardrails | [LangGraph workflow](app/graph.py) · [Guardrail classifiers](app/guardrails.py) |
| Ingestion and storage | [Ingestion](worker/ingest.py) · [PostgreSQL schema](infra/schema.sql) |
| Regression tests and evaluation | [Tests](tests/test_regressions.py) · [Benchmark runner](evaluation/atlas_evaluate.py) |

## Tech stack

| Layer | Technology |
| --- | --- |
| Web app | Python 3.12, FastAPI, Uvicorn, HTML, CSS, and JavaScript |
| RAG orchestration and generation | LangGraph and GPT-OSS-20B via Groq |
| Embeddings and retrieval | SentenceTransformers `BAAI/bge-m3` and Pinecone |
| Storage | Private Amazon S3 for documents and PostgreSQL for workspace data |
| Deployment | Docker, GitHub Actions, Amazon ECR, EC2, and Caddy |
| Optional tracing | GlassFlow Rius with content capture disabled |

## Evaluation and benchmark

The benchmark used 100 questions over seven fictional policy PDFs. It split the questions into 70 development and 30 held-out examples. The figures below are from the archived GPT-OSS-120B run. The current app defaults to GPT-OSS-20B.

| Metric | Development (70) | Held-out test (30) |
| --- | ---: | ---: |
| Retrieval Hit@5 | 98.41% (62/63) | 92.59% (25/27) |
| Macro source-page Recall@5 | 96.83% | 87.04% |
| Median end-to-end response time | 3.93 s | 3.80 s |
| P95 end-to-end response time | 5.59 s | 5.43 s |
| Provisional answer correctness | 94.29% (66/70) | 86.67% (26/30) |
| Appropriate abstentions | 7/7 | 3/3 |
| API request errors | 0 | 0 |

Hit@5 measures whether an answerable question returned a matching source page among the top five results. The provisional answer review counted 92 passes across all 100 questions. The report explains the scoring, error analysis, and reproduction steps. [Full evaluation report](evaluation/EVALUATION_REPORT.md)

[Benchmark questions](evaluation/ATLAS_100_Question_RAG_Evaluation.csv) · [Sample documents](evaluation/synthetic_corpus/) · [Saved results](evaluation/results/) · [Metrics JSON](evaluation/results/summary_metrics.json)

## Environment variables

Copy `.env.example` to `.env` and fill in the services below. Keep your `.env` file private. [Environment template](.env.example)

| Service | Settings |
| --- | --- |
| PostgreSQL | `DATABASE_URL` |
| Amazon S3 | `S3_BUCKET`, `AWS_REGION`, and credentials from the AWS credential chain or `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` |
| Pinecone | `PINECONE_API_KEY`, `PINECONE_INDEX_NAME`, and the index's `PINECONE_CLOUD` and `PINECONE_REGION` |
| Groq | `GROQ_API_KEY` and `GROQ_MODEL` (defaults to `openai/gpt-oss-20b`) |
| RAG defaults | `MIN_RELEVANCE=0.48` and `MEMORY_TURNS=6` |
| Optional tracing | `RIUS_API_KEY`, `RIUS_SERVICE_NAME`, and `RIUS_DISABLED` |

For a manually created Pinecone index, use 1,024 dimensions and cosine similarity. Browser uploads require the private S3 bucket to allow `PUT` in its CORS policy for the exact app origin.

## Run locally

Use Python 3.12, a PostgreSQL database, a private S3 bucket with AWS credentials, a Pinecone account, and a Groq API key. On Windows PowerShell, use `.venv\Scripts\Activate.ps1` for the activation step.

```bash
git clone https://github.com/bhu1421/Enterprise-AI-Chatbot.git
cd Enterprise-AI-Chatbot
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Fill in `.env` before running these commands. The local origin for S3 CORS is `http://127.0.0.1:8000`.

```bash
python scripts/init_db.py
python -m app.accounts atlas-admin --admin
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The account command prompts for a password. Sign in locally as `atlas-admin`, upload the sample employee handbook, and ask “What is the annual leave policy?” [Local app](http://127.0.0.1:8000/) · [Sample documents](evaluation/synthetic_corpus/)

Run regression checks with `python -m unittest discover -s tests`. Set `ATLAS_TEST_DATABASE_URL` to a disposable PostgreSQL database to include the database-backed tests.

## Deployment

GitHub Actions runs syntax and regression checks, publishes a commit-tagged Docker image to Amazon ECR, and deploys it through the self-hosted runner on EC2. The workflow applies the database schema, checks readiness, and restores the previous container if the replacement fails. [CI/CD workflow](.github/workflows/cicd.yaml)

1. **Set up GitHub Actions.** Create an ECR repository and configure `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, and `ECR_REPOSITORY_NAME` in the GitHub `production` environment.
2. **Prepare EC2.** Install Docker and the AWS CLI, register a Linux runner with the `atlas-ec2` label, and grant the instance role ECR pull and S3 access. Place the runtime settings in `/opt/atlas/.env` and create `/opt/atlas/hf-cache` writable by the container user.
3. **Enable HTTPS.** Caddy serves the public origin and forwards traffic to `127.0.0.1:8000`. Allow inbound TCP 80 and 443. Set the S3 CORS origin to your deployed HTTPS URL. [Caddy configuration](infra/Caddyfile)

For the public-IP setup, run Caddy on EC2 from a copy of this repository. Keep its Docker volumes so it can reuse its certificate data.

```bash
ATLAS_PUBLIC_IP=YOUR_EC2_PUBLIC_IP
sudo install -m 0644 infra/Caddyfile /opt/atlas/Caddyfile
docker run -d --name atlas-caddy --restart unless-stopped --network host \
  --env ATLAS_PUBLIC_IP="$ATLAS_PUBLIC_IP" \
  --mount type=bind,src=/opt/atlas/Caddyfile,dst=/etc/caddy/Caddyfile,readonly \
  --mount type=volume,src=atlas-caddy-data,dst=/data \
  --mount type=volume,src=atlas-caddy-config,dst=/config \
  caddy:2.11.9
```

Push to `main` or run the workflow manually after setup. Verify `GET /health/ready` at the public HTTPS origin, then close public access to port 8000.

## License

[Apache License 2.0](LICENSE)
