# DDR-RAG: Structuring and Querying Daily Drilling Reports

An AI system that turns Daily Drilling Reports (DDRs) and pressure-plot images into a structured SQLite database, then answers questions about them through a Streamlit chat app.

- **Document processing:** parses 1,000 DDR PDFs into sections, tables and text blocks, and handles tables and headings that break across pages.
- **Plot digitisation:** extracts the data points and reference curves from formation-pressure and pressure-vs-time plot images with OpenCV and Tesseract OCR.
- **Central database:** a single SQLite file (`ddr.db`) holds 17 DDR tables and 5 plot tables. Column types are inferred from the data itself.
- **Chatbot:** a ReAct agent with three retrieval tools: Text-to-SQL over the tables, hybrid BM25 + dense search over free text, and a deterministic pressure-plot interpreter. It shows its evidence for every answer.

For the full write-up, see [REPORT.md](REPORT.md).

---

## Quick start (run the app)

The repository ships with the prebuilt database and search index (`ddr.db`, `embeddings.npy`, `embeddings_docs.json`), so the app runs without re-extracting anything.

```bash
pip install -r requirements.txt
```

Create a `.env` file next to `app.py` with a key for an LLM provider (Gemini is the default):

```
GEMINI_API_KEY=your_key_here
```

Start the app:

```bash
streamlit run app.py
```

On Streamlit Community Cloud, put the same key in `.streamlit/secrets.toml` instead. The app reads it from there automatically.

### Example questions

- Which operator and rig were used on wellbore 15/9-19 A?
- Show reports mentioning a whipstock
- Is Well_01 inside the SoR pressure envelope?
- Does any measured point exceed virgin pressure for Well_02?
- How did offset-well pressure change over time for Well_05?
- What can you answer?

Each answer has a **"How I answered this"** expander. It shows every tool step: the generated SQL with its result rows, the retrieved text snippets with their wellbore and date, or the computed plot facts.

---

## Configuration

| Variable | Purpose | Default |
|---|---|---|
| `DDR_LLM_BASE_URL` | OpenAI-compatible endpoint | Gemini OpenAI endpoint |
| `DDR_LLM_MODEL` | Model name | `gemini-2.0-flash` |
| `DDR_LLM_API_KEY` | Key that overrides all provider keys | (unset) |
| `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `DEEPSEEK_API_KEY`, `OPENAI_API_KEY`, `HF_TOKEN` | Provider keys, matched to the active base URL | (unset) |
| `DDR_FALLBACK_BASE_URL` / `DDR_FALLBACK_MODEL` | Model used when the primary hits a rate limit (HTTP 429) | Groq / `llama-3.1-8b-instant` |
| `DDR_DB_PATH` | Database file | `ddr.db` |
| `DDR_EMB_PATH` / `DDR_EMB_DOCS_PATH` | Precomputed search index | `embeddings.npy` / `embeddings_docs.json` |

Supported presets: Gemini, Groq (Llama 3.3 70B or Qwen3 32B), OpenRouter, and a local Ollama model (`DDR_LLM_BASE_URL=http://localhost:11434/v1`). The presets are listed at the top of `llm.py`.

---

## Rebuilding the data (offline pipeline)

These steps are only needed to regenerate `ddr.db` and the search index from raw PDFs and plot images. Install the extra dependencies and the [Tesseract](https://github.com/tesseract-ocr/tesseract) binary first:

```bash
pip install -r requirements-extraction.txt
```

Run every command from the repository root.

**1. Extract the DDR PDFs.** This writes `<name>.extracted.json` next to each PDF, plus a combined `all_extracted.json`.

```bash
python ddr_extraction/extract_ddr.py path/to/pdf_folder
```

**2. Derive the schema.** This writes `ddr_extraction/schema_reference.json` and `ddr_extraction/schema_report.txt`.

```bash
python ddr_extraction/verify_ddr_table.py path/to/pdf_folder
```

**3. Build the DDR tables in `ddr.db`.** This also writes `ddr_extraction/column_types.json`.

```bash
python -m ddr_extraction.build_database path/to/pdf_folder
```

**4. Digitise the pressure plots.** Set `pytesseract.pytesseract.tesseract_cmd` at the top of both scripts to your Tesseract install first.

```bash
python plot_extraction/parse_graph_2.py path/to/pressure_plots          # formation plots -> out/<png>/
python plot_extraction/parse_time_plots.py path/to/pressure_time_plots out   # time-series plots -> out/<png>/
```

**5. Validate the plot extraction.** This draws overlays and writes a consistency report.

```bash
python -m plot_extraction.validate path/to/pressure_plots out
python -m plot_extraction.validate_time_series path/to/pressure_time_plots out
```

**6. Load the plot tables into `ddr.db`.** This step is additive and idempotent.

```bash
python plot_extraction/build_plot_tables.py out ddr.db
```

**7. Rebuild the semantic search index.**

```bash
python build_embeddings.py
```

---

## Project structure

```
eigroup-ddr-rag/
├── app.py                     # Streamlit chat UI
├── agent.py                   # ReAct loop: reason -> call tool -> observe -> answer
├── llm.py                     # Provider-agnostic LLM client (OpenAI-compatible) + 429 fallback
├── tool_sql.py                # Text-to-SQL tool with read-only validation
├── tool_semantic.py           # Hybrid BM25 + dense retrieval, fused with RRF
├── tool_plot.py               # Deterministic pressure-plot interpretation
├── data_dictionary.py         # Column meanings, abbreviations and SQL rules for the LLM
├── db.py                      # Read-only SQLite access
├── embedder.py                # fastembed all-MiniLM-L6-v2 encoder
├── build_embeddings.py        # Offline: encode the free-text corpus
├── ddr.db                     # Central database (DDR + plot tables)
├── embeddings.npy             # 25,013 x 384 precomputed vectors
├── embeddings_docs.json       # Docs aligned row-for-row with the vectors
├── all_extracted.json         # Raw extraction output for all 1,000 PDFs
├── requirements.txt           # App runtime dependencies
├── requirements-extraction.txt# Offline pipeline dependencies
├── ddr_extraction/
│   ├── extract_ddr.py         # PDF -> sections/tables/text (pdfplumber)
│   ├── verify_ddr_table.py    # Schema registry, orientation detection, type inference
│   ├── build_database.py      # JSON -> SQLite
│   ├── schema_reference.json  # Union schema per table
│   ├── schema_report.txt      # Universal vs partial columns per table
│   └── column_types.json      # Inferred INTEGER/REAL/DATE/TEXT per column
├── plot_extraction/
│   ├── parse_graph.py         # Early prototype: Hough-line axis detection + deskew
│   ├── parse_graph_2.py       # Formation-pressure plot extractor
│   ├── parse_time_plots.py    # Pressure-vs-time plot extractor
│   ├── utils.py               # Helpers for the prototype
│   ├── validate.py            # Overlay + checks for formation plots
│   ├── validate_time_series.py# Overlay + checks for time-series plots
│   └── build_plot_tables.py   # Extracted CSVs -> SQLite
└── .streamlit/config.toml     # Theme
```

---

## Tech stack

- **Document AI / OCR:** pdfplumber, pdfminer.six, OpenCV, Tesseract (pytesseract)
- **Storage:** SQLite
- **Retrieval:** Text-to-SQL, BM25 (rank-bm25), dense vectors (fastembed, all-MiniLM-L6-v2), Reciprocal Rank Fusion
- **LLM:** any OpenAI-compatible API. Gemini 2.0 Flash is the default, with Groq as the rate-limit fallback.
- **App:** Streamlit
