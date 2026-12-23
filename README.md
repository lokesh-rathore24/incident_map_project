# CrimeLens

**CrimeLens** is an interactive geospatial incident-mapping and threat-intelligence dashboard built with Streamlit, Folium, and OpenAI. Upload an Excel (`.xlsx`) complaint dataset to clean and classify multilingual incident descriptions (English, Devanagari Hindi, and Hinglish), geocode noisy Indian addresses, explore hotspots across side-by-side interactive maps, and generate tactical police briefings or query your data through a conversational AI Copilot.

---

## Features

- **Excel Ingestion & Template Export**
  - Upload `.xlsx` complaint logs directly in the browser.
  - Download a ready-to-fill blank template (`crimelens_sample.xlsx`) with the expected schema from the UI.
- **Multilingual AI Incident Classification (`classifier.py`)**
  - Classifies `Complaint Description` text written in English, Hindi (Devanagari), or code-mixed Hinglish into **20 standardized incident categories** using OpenAI (`gpt-4o-mini`) in batches of 50.
  - Generates a 1-sentence `AI Reasoning` explanation for each record and persists results in `classification_cache.json` to avoid duplicate API calls.
  - Includes an interactive **Review & Override Classifications** tab in the UI to correct categories in real time and save human overrides back to the cache.
- **Address Normalization & Dual-Provider Geocoding (`geocoding.py`)**
  - Cleans unstructured Indian address text by stripping relationship markers (`s/o`, `w/o`, `d/o`, `पुत्र`, `पत्नी`, etc.), stripping village/ward prefixes (`VPO`, `gaon`, `ग्राम`, `वार्ड नं.`, etc.), and normalizing common transliteration variants.
  - Supports **Google Maps Geocoding API** (when `GOOGLE_MAPS_API_KEY` is configured) or **OpenStreetMap Nominatim** (no API key required) with multi-pass fallback queries, rate limiting, and a district-centroid safeguard.
  - Caches resolved and unresolved lookups in `geocode_cache.json` and writes request logs to `nominatim.log`.
- **Interactive Multi-View Folium Maps (`app.py`)**
  - Create multiple side-by-side **Map Views** (`✨ Add New Map View`) to compare areas, categories, or date windows simultaneously.
  - Includes **Heatmap** and **MarkerCluster** overlays with custom category icons (`police_icons/`), popups displaying incident counts and `AI Reasoning`, **Search by area** focus controls, per-view date-range and category filters, and a floating legend.
  - Built-in base layer switcher: Light (`CartoDB positron`), Dark (`CartoDB dark_matter`), Satellite (`Esri.WorldImagery`), and Road (`OpenStreetMap`).
- **CrimeLens AI Hub (`app.py`)**
  - Switch output language between **English** and **Hindi** (Devanagari).
  - **AI Insights Summary**: Highlights the highest-concentration area, primary incident category, and recommended operational action (falls back to statistical summary when no OpenAI key is set).
  - **Deep Tactical Briefing**: Generates a structured 5-section briefing (Critical Threat Alerts, Targeted Patrol Blueprint, Crime Trends & Temporal Patterns, Modus Operandi Checklist, and Commander's Directive) downloadable as Markdown (`crimelens_threat_intelligence_report.md`).
  - **Chat Copilot**: Multi-turn Q&A assistant grounded in your dataset profile with quick-query prompt buttons.
- **Geocode Quality Diagnostics**
  - Inspect unique addresses, pass-1 vs. fallback resolution counts, unresolved address tables, and the full geocoded dataset.

---

## Quick Start

### Prerequisites

- Python 3.9+ (Python 3.11 recommended)
- An OpenAI API key *(optional, required for AI classification, Deep Tactical Briefing, and Chat Copilot)*
- A Google Maps Geocoding API key *(optional; falls back to free OpenStreetMap Nominatim if omitted)*

### 1. Clone the Repository

```bash
git clone https://github.com/lokesh-rathore24/incident_map_project.git
cd incident_map_project
```

### 2. Create a Virtual Environment & Install Dependencies

```bash
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure Streamlit Secrets

Create `.streamlit/secrets.toml` in the project root (this file is listed in `.gitignore` and must exist before starting the app):

```toml
# Required for AI classification, Deep Tactical Briefing, and Chat Copilot
OPEN_AI_API_KEY = "your-openai-api-key"

# Optional: uses Google Maps Geocoding API when set; otherwise uses OpenStreetMap Nominatim
GOOGLE_MAPS_API_KEY = ""
```

> **Note:** If you only want to map pre-classified data using free OpenStreetMap Nominatim geocoding, create `.streamlit/secrets.toml` with empty strings (`""`) for both keys.

### 4. Run the Application

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

### Dev Container / GitHub Codespaces

This repository includes a `.devcontainer/devcontainer.json` configuration (`Python 3.11` on Debian Bookworm) that installs `requirements.txt` and automatically starts Streamlit on port `8501`.

---

## Input Data Format (`.xlsx`)

Upload an Excel workbook (`.xlsx`) or click **Download Sample Format** in the app to download a blank `crimelens_sample.xlsx` template. Column names are matched case-insensitively with surrounding whitespace trimmed.

| Column Name | Required | Description |
| :--- | :--- | :--- |
| `Complainent Address` | **Yes** | Location, village, sector, or street address used for geocoding. *(Note exact spelling.)* |
| `Class of Incident` | **Yes** | Incident category. Populated or updated automatically when AI classification runs. |
| `Complaint Description` | Optional | Free-text narrative (English, Hindi, or Hinglish) used by the AI classifier and tactical casebook. |
| `Date of Submission` / `Incident Date` / `Date` | Optional | Enables per-view date-range filtering and temporal day-of-week analysis. |
| `Sr.No` | Optional | Record identifier included in the sample template. |

<details>
<summary><strong>Supported Incident Categories (20)</strong></summary>

1. `Cyber Crime (other than financial fraud)`
2. `Cyber Financial Fraud`
3. `Other IPC/BNS Crimes`
4. `Miscellaneous`
5. `Crime Against SC/ST`
6. `Crime against Children`
7. `Matrimonial Dispute`
8. `Illegal Immigration`
9. `Job Related Fraud`
10. `Property/Land Dispute`
11. `Other Economic Offence`
12. `Noise Pollution`
13. `Runaway Couples`
14. `Security Threat`
15. `Minor Accident`
16. `Crime Against Women`
17. `Corruption/Demand of Bribe`
18. `Lost Property`
19. `Hurt`
20. `Intimidation`

</details>

---

## Usage Workflow

1. **Upload Data**: Expand **Data Upload** and upload your `.xlsx` file (or download `crimelens_sample.xlsx` first).
2. **Set Scope & Geocode**: In **Configuration & Actions**, set your target **District** (default: `Karnal`) and **State** (default: `Haryana`; country is scoped to `India`) and run **Geocode missing addresses**.
3. **Explore Map Views**: Inspect hotspots on the interactive Folium map, switch base layers, filter by date range or incident category (`⚙️ Filter & Legend`), zoom to a locality (`🔎 Search by area`), or add side-by-side views (`✨ Add New Map View`).
4. **Analyze & Override in the AI Hub**: Switch between **English** and **Hindi**, review the summary, generate and export the **Deep Tactical Briefing**, ask follow-up questions in **Chat Copilot**, or override classifications in **Review & Override Classifications**.
5. **Audit Quality**: Use **Geocode Quality Summary** and **Show unresolved addresses** to inspect addresses that failed geocoding.

---

## Project Structure

```text
incident_map_project/
├── app.py                         # Streamlit UI, Folium maps, AI Hub, and diagnostics
├── classifier.py                  # OpenAI batch classifier, prompt rules, and cache helpers
├── geocoding.py                   # Address cleaning, Nominatim & Google geocoders, caching
├── police_icons/                  # Custom PNG marker icons for all 20 incident categories
├── requirements.txt               # Python dependencies
├── geocode_cache.json             # Local cache of geocoded address lookups
└── .devcontainer/
    └── devcontainer.json          # Codespaces / VS Code Dev Container configuration
```

Generated at runtime (gitignored):
- `.streamlit/secrets.toml` — API credentials (`OPEN_AI_API_KEY`, `GOOGLE_MAPS_API_KEY`)
- `classification_cache.json` — cached AI & manual-override classifications
- `nominatim.log` — geocoding request/cache log

---

## Operational & Privacy Notes

- **Nominatim Rate Limits**: When geocoding without a Google Maps API key, requests to OpenStreetMap Nominatim are paced at `1.1` seconds per request (`MIN_REQUEST_INTERVAL_SECONDS`) with automatic retries.
- **Data Privacy**: Uploaded complaint descriptions are sent to the OpenAI API when `OPEN_AI_API_KEY` is configured, and addresses are sent to Google Maps or OpenStreetMap Nominatim during geocoding. Sanitize personally identifiable information (PII) before uploading sensitive datasets or committing local cache files (`geocode_cache.json`, `classification_cache.json`).
