# EKAI (Engineering Knowledge & Intelligence Agent)

EKAI is a lightweight **Streamlit prototype** for evaluating engineering project ideas and reviewing project descriptions. It pairs deterministic rule-based scoring with optional OpenAI-generated explanations.

---

## Features
- Interactive **Streamlit web interface** with two modes:
  - **Idea Evaluation** — rule-based scoring for viability, differentiation, and resume impact, with `BUILD`, `PIVOT`, or `KILL` verdicts and action lists.
  - **Project Critique** — rule-based scoring for code quality, architecture, ML depth, and documentation, with strengths, weaknesses, and suggestions.
- Optional **AI explanation layer** (`gpt-4o-mini` via the OpenAI API) that degrades gracefully if no API key is configured or the request fails.
- In-session evaluation history (stores the latest entries for the current browser session).

> **Note:** EKAI is currently a prototype. Core scoring uses deterministic keyword rules, and history is stored only in Streamlit session state (not persisted to disk).

---

## Project Structure

```text
EKAI/
├── app.py                     # Streamlit UI, navigation, and session history
├── ekai_core/
│   ├── __init__.py            # Package initializer
│   ├── strategist.py          # Rule-based idea evaluation logic
│   ├── critic.py              # Rule-based project critique logic
│   └── ai_explainer.py        # Optional OpenAI explanation wrapper
├── .env.example               # Placeholder environment variable template
├── .gitignore                 # Ignored local/generated files
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation
```

---

## Requirements
- **Python 3.9 or higher**
- Internet connection to install dependencies (and to call the OpenAI API when `OPENAI_API_KEY` is configured)

---

## Setup & Run

### 1. Clone the repository
```bash
git clone https://github.com/Ekansharora26/EKAI.git
cd EKAI
```

### 2. Create and activate a virtual environment
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure environment variables (optional)
Copy `.env.example` to `.env` and add your OpenAI API key if you want LLM-generated explanations:

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```

**macOS / Linux:**
```bash
cp .env.example .env
```

Then set `OPENAI_API_KEY` inside `.env`. Never commit `.env` or real API keys to Git. If no key is configured, EKAI still runs and shows a fallback message for the AI explanation section.

### 5. Run EKAI
```bash
streamlit run app.py
```
