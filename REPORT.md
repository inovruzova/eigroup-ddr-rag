# AI System for Structuring and Querying Daily Drilling Reports (DDRs)

## Technical Report

---

## 1. Summary

This project delivers an end-to-end system that reads technical Daily Drilling Reports (DDRs) and pressure-plot images, structures their content into a central SQL database, and answers natural-language questions about them through an LLM-powered chatbot deployed with Streamlit.

The system has three layers, matching the target architecture:

1. **Input and document processing.** Native-text PDF parsing detects the sections, tables and text blocks of each DDR. A computer-vision and OCR pipeline digitises pressure plots. Everything is saved to SQLite.
2. **Understanding and analytics.** A schema registry, evidence-based column-type inference and a hand-written data dictionary turn raw extractions into a typed, date-keyed, queryable database. Deterministic analytics on the pressure data cover envelope checks, virgin-pressure exceedance and trend direction.
3. **Chatbot and user interaction.** A ReAct agent chooses between Text-to-SQL, hybrid semantic search and a plot-interpretation tool, then answers using only the evidence those tools return. The evidence is shown in the UI.

**Headline numbers**

| Item | Value |
|---|---|
| DDR PDFs processed | 1,000 |
| Wellbores covered | 14 |
| Report periods | 1992 – 2018 |
| DDR section tables built | 17 (plus the `reports` master table) |
| Typed columns | 172 (70 REAL, 14 INTEGER, 3 DATE, 85 TEXT) |
| Operation rows | 11,196 |
| Pressure plots digitised | 60 (30 formation-pressure, 30 pressure-vs-time) |
| Free-text passages indexed for search | 25,013 |
| Chat tools | 4 (`sql`, `semantic`, `plot`, `meta`) |

---

## 2. Scope delivered against the brief

| Brief requirement | What was built |
|---|---|
| Parse the structure of DDRs (sections, tables) | `extract_ddr.py` detects bold section headings by font, finds tables, attaches each table to its heading, captures prose sections, and repairs sections split across page breaks. |
| Extract numeric and tabular data from text and images using OCR and image processing | DDR tables and values come from the PDF text layer. Plot values come from images via OpenCV (axis detection, colour masking, blob detection) and Tesseract OCR (axis-label reading). |
| Save extracted data into an SQL database | `build_database.py` and `build_plot_tables.py` write a single SQLite file, `ddr.db`, with 22 tables. |
| Parameter extraction and a structured time-series database across multiple days | Every report row carries `wellbore_id`, `period_start` and `period_end`. Parameter tables (operations, drilling fluid, pore pressure, surveys, gas readings, bit records and others) link to it by `report_id`, so any parameter can be queried as a time series per wellbore. Plot time series are stored as monthly pressure readings per offset well. |
| Trend analysis and anomaly detection | For formation plots, measured pressures are classified against the SoR MIN/BASE/MAX envelope and checked against virgin pressure, and a depth trend is fitted. For time-series plots, a per-offset-well direction (rising, falling or flat) and min/max are computed. |
| Chatbot that queries structured data with retrieval methods | Text-to-SQL tool grounded in a data dictionary. Read-only database plus a SQL validator. |
| Answer questions from extracted tables and text | Hybrid BM25 + dense retrieval over summaries, operation remarks, lithology, stratigraphy and equipment-failure remarks, fused with Reciprocal Rank Fusion. |
| Describe pressure plots using image processing in the chatbot | The `plot` tool explains plots in words from the data digitised by the image-processing pipeline. |
| Research topics: RAG, Text2SQL, OCR/Document AI, image processing for plots, LLM chatbots | All applied, see sections 5–7. |
| Streamlit deployment, central database, chat interface explaining plots | Streamlit chat app over the central `ddr.db`, with an evidence panel per answer and Streamlit-secrets support for cloud deployment. |

---

## 3. Data

### 3.1 Daily Drilling Reports

- **1,000 PDF reports** named `<wellbore>_<YYYY>_<MM>_<DD>.pdf`, for example `15_9_19_A_1980_01_01.pdf`.
- Each report is 1–3 pages: 761 have two pages, 237 have one and 2 have three.
- **14 wellbores:** 15/9-19 A, 15/9-19 B, 15/9-19 BT2, 15/9-19 S, 15/9-19 ST2, 15/9-F-10, 15/9-F-11, 15/9-F-11 A, 15/9-F-11 B, 15/9-F-11 T2, 15/9-F-12, 15/9-F-14, 15/9-F-15 and 15/9-F-15 A.
- **Operators:** Statoil (710 reports) and StatoilHydro (289).
- **Rigs:** Mærsk Inspirer (625), Byford Dolphin (208) and Treasure (166).
- **Report periods** run from 1992 to 2018. One report carries a placeholder date of 1979-12-31.

The PDFs are digitally generated, so their text layer is accurate. The extractor reads that layer directly and does not OCR the reports, which keeps every value verbatim.

### 3.2 Pressure plots

There are two kinds of plot image, 30 of each. Both have one subject well per plot, labelled `Well_01` to `Well_30`.

| Plot kind | File pattern | Content |
|---|---|---|
| Formation pressure profile | `Well_NN_pressure_profile.png` | Measured pressure points (black dots) against depth (TVD sub sea, ft). It also has three Scheme of Requirements (SoR) reference curves, MIN (red), BASE (grey) and MAX (blue), and a dashed purple vertical line for virgin pressure. |
| Pressure vs time | `pressure_time_plot_NN.png` | Scatter series for four offset wells in matplotlib tab10 colours. Pressure (psi) is on the y-axis and dates on the x-axis, with labels rotated 45°. The legend sits inside the axes. |

---

## 4. System architecture

```mermaid
flowchart LR
    subgraph L1["1 · Input & document processing (offline)"]
        PDF[DDR PDFs] --> EX[extract_ddr.py<br/>pdfplumber: headings, tables,<br/>text sections, page-break repair]
        EX --> JS[*.extracted.json]
        JS --> VR[verify_ddr_table.py<br/>schema registry + type inference]
        VR --> BD[build_database.py]
        PNG1[Formation plots] --> PG[parse_graph_2.py<br/>OpenCV + Tesseract]
        PNG2[Time-series plots] --> PT[parse_time_plots.py<br/>OpenCV + Tesseract]
        PG --> CSV[out/&lt;plot&gt;/*.csv]
        PT --> CSV
        CSV --> VAL[validate*.py<br/>overlays + checks]
        CSV --> BP[build_plot_tables.py]
    end

    BD --> DB[(ddr.db<br/>SQLite)]
    BP --> DB
    DB --> EMB[build_embeddings.py<br/>fastembed MiniLM]
    EMB --> IDX[(embeddings.npy<br/>+ docs.json)]

    subgraph L2["2 · Understanding & analytics"]
        DD[data_dictionary.py<br/>column meanings + SQL rules]
        TP[tool_plot.py<br/>envelope, virgin, trends]
    end

    subgraph L3["3 · Chatbot & interaction (runtime)"]
        UI[app.py<br/>Streamlit chat] --> AG[agent.py<br/>ReAct loop]
        AG --> TS[tool_sql.py<br/>Text-to-SQL]
        AG --> SE[tool_semantic.py<br/>BM25 + vector + RRF]
        AG --> TP
        AG --> ME[meta]
        AG <--> LLM[llm.py<br/>OpenAI-compatible API<br/>+ 429 fallback]
    end

    DB --> TS
    DD --> TS
    IDX --> SE
    DB --> TP
```

The heavy work runs offline: PDF parsing, OCR, database build and corpus embedding. At runtime the app opens the database read-only and loads the prebuilt vectors. The only encoding it does is for the user's query, which keeps the app responsive on a small cloud instance.

---

## 5. Layer 1: document processing

### 5.1 DDR structure parsing (`ddr_extraction/extract_ddr.py`)

Each page is processed with pdfplumber:

1. **Character de-duplication.** `page.dedupe_chars(tolerance=1)` removes doubled glyphs that some PDF generators emit.
2. **Table detection.** `page.find_tables()` returns table bounding boxes and cell grids.
3. **Heading detection.** Text lines are extracted with character-level font information. A line counts as a section heading when all of these hold:
   - at least 90% of its characters are in a bold or black font;
   - its font size is larger than the page's most common (body) size;
   - it does not sit inside a table's vertical span;
   - it is not the document title, "Summary report".
4. **Heading-to-table assignment.** Each table takes the nearest heading above it that overlaps it horizontally and sits within 28 pt of the table's top edge. Headings that claim no table become **text sections**. A text section's body is every line between the heading and the next heading or table, which captures prose blocks such as *Summary of activities* and *Summary of planned activities*.
5. **Output record** per item: `{heading, kind: "table"|"text", continuation, bbox, rows|text}`, ordered by vertical position on the page.

**Cross-page handling.** A section can break across pages in two ways, and both are repaired:

- **Table overflow.** When a page's first table has no heading, it inherits the last heading from the previous page and is marked `continuation: true`.
- **Stranded heading.** Sometimes a heading is left alone at the bottom of a page, or a grey heading bar is captured as its own one-cell table. A reconciliation pass over the whole document hands that lone heading to the next table that has no heading or was force-continued. Whether that table is a fresh start or a data continuation depends on its first row: a header row (labels) means a fresh start, and a data row means a continuation. Values are recognised as numbers, `HH:MM` times or ISO dates.

The output is one `<name>.extracted.json` per PDF plus a combined `all_extracted.json`. Values are kept verbatim: no sentinel handling or row dropping happens at this stage.

### 5.2 Schema discovery and consistency check (`ddr_extraction/verify_ddr_table.py`)

DDR sections come in two orientations, and the code tells them apart from the data:

- **Horizontal tables**, such as *Operations* or *Survey station*, have a header row followed by data rows. A table is treated as horizontal if any cell in column 0 below the header looks like a value. A table with only a header, whose data rows are on the next page, is caught by a fallback rule: a multi-cell label row with no values anywhere.
- **Vertical records**, such as *Drilling fluid*, are `label | value | value …` blocks, with one column per sample.

Further rules make the schema robust:

- **Group-label prefixing.** In *Drilling fluid*, the group labels *Solids*, *Viscometer tests* and *Filtration tests* carry no value and become prefixes for the fields under them, giving columns such as `viscometer_tests_plastic_visc` and `filtration_tests_cake_thickn_hpht`. A group label is told apart from a member field with a similar name by the absence of unit parentheses, so `Solids` is a group label and `Solids ()` is a field. Rows of a record that splits across pages are accumulated before prefixing, so the prefix carries over the break.
- **Report metadata read from text, not tables.** The metadata block is a flat list of `Label: value` pairs, and `find_tables()` misses it on some older layouts. The label set is therefore learned from the files where the block extracted cleanly (tables in which more than 60% of the keys end in `:`). Each label is then matched in the page text with a regex that tolerates unit suffixes such as `(mMD)`. Anchoring on known labels keeps the colons inside times like `13:51` from being mistaken for separators.
- **Column-name normalisation.** Names are lower-cased, unit parentheses and newlines removed, and the result turned into a slug, so `Depth mMD:` becomes `depth_mmd`.
- **Noise filtering.** Title banners, empty stubs and one-cell tables are skipped.

A registry accumulates the **union of columns per table** across all 1,000 files and records how many files contain each column. It writes:

- `schema_reference.json`: the reference schema used to generate the database DDL;
- `schema_report.txt`: for each table, the columns present in every file and the *partial* columns. The report separates genuine layout variants from extraction artifacts. For example, `depth_tvd` and `depth_mtvd` both appear in *Lithology information* and *Gas reading information* because older and newer reports label the column differently.

Schema-report results across the 1,000 files:

| Section table | Files containing it | Columns |
|---|---|---|
| reports | 1000 | 31 |
| summary_of_activities | 1000 | 1 |
| summary_of_planned_activities | 1000 | 1 |
| operations | 995 | 6 |
| drilling_fluid | 736 | 30 |
| pore_pressure | 475 | 5 |
| survey_station | 186 | 5 |
| lithology_information | 178 | 8 |
| equipment_failure_information | 148 | 7 |
| gas_reading_information | 127 | 14 |
| stratigraphic_information | 56 | 3 |
| bit_record | 52 | 14 |
| log_information | 41 | 6 |
| casing_liner_tubing | 31 | 14 |
| core_information | 13 | 8 |
| perforation_information | 11 | 6 |
| welltest_information | 2 | 13 |

### 5.3 Column-type inference

Storage types are inferred deterministically, from every non-empty value seen in each column across the corpus:

- A column becomes **INTEGER**, **REAL** or **DATE** only if **100%** of its values match that type's pattern. A single exception keeps it **TEXT**, so the columns that stay TEXT double as a data-quality review list and nothing is silently coerced.
- Values with a **leading zero**, such as `01` or `007`, keep a column TEXT, because a padded value is an identifier rather than a quantity. Plain `0` and decimals like `0.5` are not affected.
- **Code columns** (`iadc_code` and any `*_code`) are forced to TEXT even when every value is numeric, because nobody does arithmetic on a code.
- DATE columns are stored as ISO text. That sorts correctly and works with SQLite's `date()` and `strftime()`.

Result: 172 columns typed as 70 REAL, 14 INTEGER, 3 DATE and 85 TEXT, saved in `column_types.json`.

### 5.4 Database build (`ddr_extraction/build_database.py`)

- **`reports`** is the master table, one row per PDF. It has a surrogate `report_id` primary key, plus `wellbore_id`, `period_start` and `period_end` parsed from the page header (`Wellbore: … Period: … - …`), plus the 31 metadata columns: status, operator, rig, spud date, water depth, RKB elevation, HPHT flag, distance drilled, hole diameter, formation strength, last-casing depth and others.
- **Every other section** becomes a child table with an `id` primary key and a `report_id` foreign key to `reports`. Text sections become a single `content` column.
- **No natural key on reports.** `report_number` restarts with each drilling campaign, so the pair (`wellbore_id`, `report_number`) is not unique. The surrogate `report_id` is the only identity the data supports.
- Vertical records are expanded into one row per sample column. Horizontal tables keep their header across continuation pages and skip repeated header rows.
- Loading is per file, with failures caught and counted. All 1,000 files loaded.

### 5.5 Pressure-plot digitisation (image processing + OCR)

#### 5.5.1 Prototype (`plot_extraction/parse_graph.py`, `utils.py`)

The first approach used classical line detection: grayscale, Gaussian blur, Canny edges, then a probabilistic Hough transform. It picked the longest near-bottom horizontal line and near-left vertical line as the axes, trimmed them where 20 consecutive white pixels appeared, measured their angles to compute a deskew rotation, placed evenly spaced ticks and read their labels with OCR. This established the axis-calibration-by-OCR idea that the production extractors refined.

#### 5.5.2 Formation-pressure extractor (`plot_extraction/parse_graph_2.py`)

A fully deterministic extractor (no model training) for matplotlib-style formation plots:

1. **Axes box.** The plot spines are the darkest near-full-length runs of rows and columns, those with more than 70% of the maximum dark-pixel count. Their extremes give the box edges L, R, T, B.
2. **Tick detection.** Tick marks are found as clusters of dark pixels in a narrow strip just outside the bottom and left spines.
3. **Label OCR.** For each tick:
   - Crop the label region. For the x-axis, only the first contiguous band of dark rows below the spine is used, so the axis title further down cannot pollute the read.
   - Tighten the crop to the glyphs' bounding box, pad it, upscale 4× with cubic interpolation and apply Otsu thresholding.
   - Read it with Tesseract in single-word mode (`--psm 8`) with a digits-only whitelist.
4. **Robust calibration.** Fit `value = a·pixel + b` per axis, then drop outliers (residual above 3× the median, which catches bad OCR reads) and refit, up to three times. This gives `x → psi` and `y → depth`.
5. **Measured points.** A black-colour mask feeds connected-component analysis. Components are kept if they are dot-sized (0.5–2× the median area) and round (width ≈ height), and their centroids are converted to (depth, psi).
6. **SoR reference curves.** Colour masks for MIN (red), BASE (grey) and MAX (blue) are sampled every 8 px down the plot. At each row the median x of matching pixels gives the curve value. The three curves are then aligned on a common depth grid.
7. **Virgin pressure.** The column with the most purple pixels marks the dashed vertical line, and its x position is converted to psi.
8. **Output** per plot in `out/<png>/`: `measured_points.csv`, `reference_lines.csv` and `extraction_summary.csv` (virgin pressure).

#### 5.5.3 Pressure-vs-time extractor (`plot_extraction/parse_time_plots.py`)

It uses the same spine, calibrate, mask and blob structure, adapted to time-series scatter plots:

- **Rotated date labels.** The whole label band under the x-axis is deskewed in one step: it is rotated by a candidate angle (−45° first, the matplotlib default, then −42°, −40°, −38° and −48°), upscaled and thresholded, then OCR'd with sparse-text mode (`--psm 11`). Each `YYYY-MM` read is mapped back through the inverse rotation to its original x position and snapped to the nearest detected tick. The angle that recovers the most dates wins, and the search stops early once every tick is matched.
- **Calibration to months.** Dates become ordinal months (`year·12 + month−1`). A robust linear fit maps pixel to month and pixel to psi.
- **Series by colour.** Each offset well's dots are found with a tolerant mask around its tab10 colour, then filtered to round, dot-sized blobs.
- **Legend removal.** The legend lives inside the axes, so its colour swatches would otherwise be read as data. The extractor finds the legend's frame, a hollow light-grey rectangle in the 170–218 grey range, which is distinct from the gridlines (about 223) and the white background, and drops only the blobs inside it. Real points that share a date are left alone. If a plot has no legend frame, a fallback removes any column of at least three colours that are evenly spaced vertically: real same-date data has irregular gaps, while legend swatches are evenly spaced.
- **Output:** `points.csv` (well, `YYYY-MM`, psi) and a per-series summary.

#### 5.5.4 Validation against the images (`validate.py`, `validate_time_series.py`)

There is no ground-truth table for the plots, so the images themselves are the reference. For every plot, the extracted CSVs are converted back to pixel coordinates by inverting the calibration and drawn over the original image as `validated_overlay.png`:

- formation plots: magenta rings on the measured points, coloured crosses tracing MIN, BASE and MAX, and a line at virgin pressure;
- time-series plots: a ring in each well's colour plus a cross on every point.

If the markers land on the original marks, the extraction is faithful. Each plot also gets internal consistency checks, collected in `validation_report.csv`:

- **Formation:** MIN < BASE < MAX holds at every sampled depth (violations are counted); every measured point lies within the calibrated x-range; and the count of measured points inside the envelope.
- **Time series:** every point lies inside the calibrated date and psi ranges, with a point count per well.

#### 5.5.5 Loading the plot tables (`plot_extraction/build_plot_tables.py`)

Five tables are added to the same `ddr.db`:

| Table | Content |
|---|---|
| `formation_pressure_plots` | one row per formation plot: `source_file`, `well_label`, `virgin_pressure_psi` |
| `formation_measured_points` | `plot_id`, `depth_ft`, `pressure_psi` |
| `formation_reference_lines` | `plot_id`, `depth_ft`, `min_psi`, `base_psi`, `max_psi` |
| `timeseries_pressure_plots` | one row per time-series plot: `source_file`, subject `well_label` |
| `timeseries_pressure_points` | `ts_plot_id`, `offset_label` (`Offset_1`–`Offset_4`), `obs_month`, `pressure_psi` |

Design points:

- **Plot type** is detected from which CSVs a folder contains.
- **Well labels** come from the file name. `pressure_time_plot_05` maps to the subject `Well_05`, which joins to the formation plot of the same well. The four series inside a time-series plot are *offset* wells local to that plot, so they are stored as `Offset_N` and never confused with subject wells.
- **Additive and idempotent.** Tables are created only if they don't exist, a `source_file` that is already loaded is skipped, and re-running `build_database.py` never touches these tables.
- **Two separate data islands.** DDR wellbores (`15/9-19 A`) and plot wells (`Well_05`) share no key, so the system never joins across them, and the chatbot is told so explicitly.

Loaded: 30 formation plots with 300 measured points (10 per plot) and 930 reference-line rows (31 per plot, with no missing MIN/BASE/MAX values). Also 30 time-series plots with 708 points, 17–28 per plot. These cover June 2015 to July 2019 and range from 1,987 to 5,588 psi.

---

## 6. Layer 2: understanding and analytics

### 6.1 Final database

| Table | Rows |
|---|---|
| reports | 1,000 |
| operations | 11,196 |
| drilling_fluid | 1,377 |
| survey_station | 1,040 |
| summary_of_activities | 1,000 |
| summary_of_planned_activities | 1,000 |
| pore_pressure | 627 |
| gas_reading_information | 319 |
| lithology_information | 303 |
| equipment_failure_information | 249 |
| stratigraphic_information | 168 |
| casing_liner_tubing | 68 |
| bit_record | 56 |
| log_information | 43 |
| perforation_information | 20 |
| core_information | 14 |
| welltest_information | 2 |
| formation_pressure_plots / measured_points / reference_lines | 30 / 300 / 930 |
| timeseries_pressure_plots / points | 30 / 708 |

**Time-series structure across days.** Each daily report is a row in `reports` with its wellbore and 24-hour period. Every parameter table links to it, including timed operations with end depth, mud density and viscosity per sample, pore-pressure readings with equivalent mud weight, survey inclination and azimuth by depth, gas readings (C1–iC5), and bit runs with ROP. A single SQL query can therefore return any parameter over time for a wellbore, and the chatbot does this on demand.

### 6.2 Data dictionary (`data_dictionary.py`)

The schema supplies column names. The data dictionary supplies what the columns mean and the rules that keep generated SQL correct. It is sent with every Text-to-SQL call and has four parts:

- **Schema by island:** DDR tables and plot tables listed separately.
- **Column notes** for names that aren't self-explanatory, such as `equ_mud_weight`, `bhst`, `form_rop`, `c1`, `virgin_pressure_psi` and `offset_label`. Examples:
  - `report_creation_time` is when the *digital* report was generated, often 2018, not the drilling date;
  - `tight_well` is a confidentiality flag.
- **Abbreviations:** MD, TVD, RKB, MSL, SoR, HPHT, ROP, BHA, TIH, BHST, IADC, GOR and BHP.
- **Seven global rules:**
  1. Never join DDR tables to plot tables. Inside the plot island, subject `well_label` may be joined, but `offset_label` is local to its plot.
  2. `-999.99` is a missing-value sentinel and must be excluded before aggregating. For example, `dist_drilled` holds it in 707 of the 1,000 reports.
  3. NULL or empty means not recorded. Never invent a value.
  4. `report_number` is not unique. Identify wells by `wellbore_id`.
  5. Some period dates are placeholders (for example 1979-12-31).
  6. Units: DDR depths in metres, plot depths in feet, pressures in psi. Never mix them.
  7. One read-only SQLite SELECT; `LIKE` for wellbore matching; `CAST` when a number is stored as text.

### 6.3 Pressure analytics and anomaly flags (`tool_plot.py`)

All numbers are computed deterministically in Python and NumPy. The LLM only chooses which plot kind and which well a question refers to.

**Formation plots: envelope check**

- For each measured point, MIN, BASE and MAX are linearly interpolated (`numpy.interp`) at that point's depth.
- Each point is classified as *above MAX*, *below MIN*, *between MIN and BASE* or *between BASE and MAX*.
- Points above MAX or below MIN are flagged as **outside the SoR envelope**. Points above the plot's virgin pressure are flagged as **exceeding virgin pressure**.
- Per well, the tool returns these counts and an `all_inside_envelope` flag, the depth and pressure ranges, and a **depth trend** from a linear fit: *increases*, *decreases* or *roughly constant with depth*.

Applying the same logic to the stored data for all 30 wells gives:

| Outcome | Count |
|---|---|
| Measured points | 300 |
| Inside the SoR envelope | 292 |
| Above MAX | 1 |
| Below MIN | 7 |
| Above virgin pressure | 1 |
| Wells with every point inside the envelope | 23 of 30 |

**Time-series plots: offset-well trends**

For each subject well and offset well, the tool reports the number of points, the first and last month, min/max psi, first and last psi, and an overall direction: *rising* or *falling* if the net change exceeds 20 psi, otherwise *flat*.

---

## 7. Layer 3: chatbot and user interaction

### 7.1 Agent (`agent.py`)

A compact **ReAct** loop with up to four tool calls per question:

1. The LLM receives the question, the last five turns of conversation (so follow-ups like "that well" resolve), the list of available DDR wellbores and plot wells, and the scratchpad of earlier steps.
2. It replies with one JSON step: either `{"thought", "action": "sql|semantic|plot|meta", "input"}` or `{"thought", "action": "final", "answer"}`.
3. The tool runs, and its observation (truncated to 3,000 characters) is appended to the scratchpad.
4. When the model finishes or the tool budget runs out, a final plain-prose answer is produced under strict grounding rules:
   - use only tool evidence and never invent values;
   - say "not recorded" for nulls, and treat −999.99 as missing;
   - always state units;
   - never imply a link between DDR wells and plot wells.

A defensive unwrapping step keeps a raw JSON envelope from ever leaking into the chat bubble.

Tool routing as described to the model:

| Tool | Used for |
|---|---|
| `sql` | Structured facts, counts, exact values and filters: operator, rig, depths, HPHT, activities on a date, raw plot values |
| `semantic` | Fuzzy free-text questions, for example whipstock, kick or losses, or "what was done when X" |
| `plot` | Interpreting pressure plots: envelope, virgin pressure, pressure vs depth, offset-well pressure over time |
| `meta` | What data exists, what the assistant can do, which wells are available |

### 7.2 Text-to-SQL tool (`tool_sql.py`)

- The question and the full data dictionary go to the LLM, which returns `{"sql", "rationale"}`, or an empty SQL with a reason when the tables can't answer.
- **Safety in depth:**
  - the database connection is opened **read-only** (`mode=ro`);
  - a validator also rejects multiple statements, anything that is not `SELECT` or `WITH`, and any write or DDL keyword.
- Results are capped at 200 rows. The first 50 go back to the agent, along with the row count and a truncation flag.

### 7.3 Hybrid semantic search tool (`tool_semantic.py`)

- **Corpus:** 25,013 non-empty free-text fields, each carrying its `report_id`, `wellbore_id` and period, so every hit traces back to a report:

  | Source field | Passages |
  |---|---|
  | operations activity | 11,196 |
  | operations remark | 11,196 |
  | activity summaries | 960 |
  | planned-activity summaries | 950 |
  | lithology descriptions | 294 |
  | equipment-failure remarks | 249 |
  | stratigraphic descriptions | 168 |

- **Sparse retrieval:** BM25 (Okapi) with a stop-word list that drops function words and query framing such as "show" or "mentioning". Domain tokens like `9`, `5/8`, `tih` and `c1` are kept, so exact drilling jargon matches.
- **Dense retrieval:** `all-MiniLM-L6-v2` sentence embeddings (384-dim) through fastembed's ONNX runtime, with no PyTorch. Vectors are L2-normalised, so cosine similarity is a dot product.
- **Fusion:** Reciprocal Rank Fusion (k = 60) over the top 30 results from each retriever, returning the top 5.
- **Precomputed index:** `build_embeddings.py` encodes the corpus once, offline, into `embeddings.npy` (25,013 × 384, float32) and `embeddings_docs.json`, aligned row for row. A mismatch between the two is a hard error. At runtime only the query is encoded, and the app warms the index and encoder once per process. If the vectors are missing, search falls back to BM25 only.

### 7.4 Plot tool (`tool_plot.py`)

An LLM router returns `{"kind": "formation|timeseries", "well"}`, and the well is checked against the list of known wells. The tool then calls the deterministic analytics from section 6.3: a formation check for the named well, a time-series description for the named well or all wells, or a formation check for every well when no well is named. The agent turns those facts into a natural-language description of the plot.

### 7.5 LLM layer (`llm.py`)

- One module talks to the LLM through the **OpenAI-compatible chat API**, so switching provider is a configuration change and needs no code. Built-in presets:
  - Gemini 2.0 Flash (the default);
  - Groq: Llama 3.3 70B, or Qwen3 32B;
  - OpenRouter;
  - a local **Ollama** model.
- **Key resolution:** `DDR_LLM_API_KEY` overrides everything. Otherwise the key matching the active provider's URL is used, so an unrelated key can't shadow it.
- **JSON mode** is requested with `response_format`. If a provider rejects it, the call retries without it, and the JSON is pulled out of code fences or surrounding text.
- **Reasoning traces** (`<think>…</think>`) are stripped.
- **Rate-limit fallback:** on HTTP 429 the same call is retried once on a smaller Groq model with a higher daily limit (`llama-3.1-8b-instant`), and the UI tells the user the fallback answered.
- Temperature is 0 for reproducibility.

### 7.6 User interface (`app.py`)

- A Streamlit chat with history and clickable example questions in the sidebar.
- **An evidence panel on every answer**, "How I answered this", showing:
  - the agent's reasoning and each tool step with its input;
  - for SQL, the generated query and a table of result rows;
  - for semantic search, the retriever mode (`bm25+vector`) and each hit with wellbore, date and source table and column;
  - for plots, the computed facts as JSON.
- The sidebar shows database status: the path and the number of tables.
- A warning appears early if no LLM key is configured.
- Theme: a fixed accent colour, with background and text following the browser's light or dark mode.

---

## 8. Deployment

- **Streamlit app:** `streamlit run app.py`.
- **Cloud-ready packaging:**
  - runtime dependencies (`requirements.txt`) are kept apart from the heavier offline extraction dependencies (`requirements-extraction.txt`: pdfplumber, OpenCV, Tesseract, matplotlib), so the deployed app installs only what it needs;
  - `ddr.db` and the embedding files are committed on purpose because the app needs them at runtime, while raw PDFs, PNGs and intermediate outputs are git-ignored;
  - API keys are read from `.env` locally or from **Streamlit secrets** in the cloud, and both are git-ignored;
  - fastembed (ONNX) was chosen over sentence-transformers/PyTorch to fit Streamlit Community Cloud's 1 GB memory and avoid model-loading lag;
  - a Dev Container configuration (Python 3.11) installs the requirements and starts the app on port 8501.
- **Central database:** every DDR and plot lives in a single SQLite file. Running the build scripts with new PDFs or plots adds them to the same store, and the plot loader skips anything already loaded.

---

## 9. Key design decisions

| Decision | Rationale |
|---|---|
| Native PDF text instead of OCR for DDRs | The reports are digitally generated, so the text layer is exact. OCR would only add recognition errors. |
| Faithful extraction, with cleaning deferred to query time | Sentinels (−999.99), placeholder dates and empty units are stored verbatim and handled through data-dictionary rules, so no information is lost or silently changed. |
| Evidence-based typing (100% rule) | A column is numeric only if every value is, and the columns left as TEXT become the data-quality review list. |
| Schema as the union of columns, with a partial-column report | Keeps real layout variants (TVD vs mTVD) and makes extraction artifacts visible. |
| Deterministic plot extraction (OpenCV + OCR) | No training data needed. Results can be explained and checked visually with overlays. |
| Deterministic plot analytics | Envelope membership and virgin-pressure checks are arithmetic, so they are computed rather than generated by the LLM. |
| Two-island data model with no cross joins | DDR wellbores and plot wells share no key, and stating that explicitly prevents made-up links. |
| Hybrid BM25 + dense retrieval with RRF | Drilling text is short and full of acronyms. BM25 catches exact terms and vectors catch paraphrases. |
| Read-only database plus SQL validator | The chatbot cannot change the corpus whatever the LLM generates. |
| Offline embedding, online query-only encoding | Keeps the app responsive on small cloud instances. |
| Provider-agnostic LLM layer with fallback | Free-tier rate limits don't break the demo, and the model can be swapped by configuration. |
| Evidence shown for every answer | Users can verify the SQL, the rows and the snippets behind each claim. |

---

## 10. Technology stack

| Area | Tools |
|---|---|
| Document AI | pdfplumber, pdfminer.six, pypdfium2 |
| Computer vision and OCR | OpenCV (Canny/Hough in the prototype, colour masking, connected components, affine deskew), Tesseract via pytesseract |
| Data | SQLite, pandas, NumPy |
| Retrieval | Text-to-SQL, BM25 (rank-bm25), fastembed `all-MiniLM-L6-v2`, Reciprocal Rank Fusion |
| LLM | OpenAI-compatible client: Gemini 2.0 Flash (default), Groq Llama 3.1/3.3 and Qwen3, OpenRouter, Ollama |
| Agent | ReAct-style tool-calling loop with JSON actions |
| App and deployment | Streamlit, Streamlit secrets, Dev Container |

---

## 11. Repository map

| Path | Role |
|---|---|
| `ddr_extraction/extract_ddr.py` | PDF → sections, tables and text, with page-break repair |
| `ddr_extraction/verify_ddr_table.py` | Schema registry, orientation detection, type inference |
| `ddr_extraction/build_database.py` | Extracted JSON → typed SQLite tables |
| `ddr_extraction/schema_reference.json`, `schema_report.txt`, `column_types.json` | Generated schema artifacts |
| `plot_extraction/parse_graph.py`, `utils.py` | Hough-transform prototype |
| `plot_extraction/parse_graph_2.py` | Formation-pressure plot extractor |
| `plot_extraction/parse_time_plots.py` | Pressure-vs-time plot extractor |
| `plot_extraction/validate.py`, `validate_time_series.py` | Overlay-based validation |
| `plot_extraction/build_plot_tables.py` | Plot CSVs → SQLite |
| `data_dictionary.py` | Column meanings, abbreviations, SQL rules |
| `db.py` | Read-only database access |
| `tool_sql.py`, `tool_semantic.py`, `tool_plot.py` | Agent tools |
| `embedder.py`, `build_embeddings.py` | Dense encoder and offline index build |
| `llm.py` | LLM client with provider presets and fallback |
| `agent.py` | ReAct agent |
| `app.py` | Streamlit UI |
