
# AI Resume Screener

A lightweight tool that compares a candidate resume against a job description, produces a compatibility score, and, when appropriate, generates a tailored cover letter.

**Key idea:** the system semantically compares the resume and job description to compute a compatibility score; if the score meets a threshold, it can produce a concise, targeted cover letter using an LLM.

**Features**
- Fast semantic comparison of resume vs job description
- Compatibility score output for easy screening
- Optional generated cover letter based on the score
- Simple Streamlit UI for quick testing and demonstration

## Quick Start

Prerequisites:
- Python 3.9+ (3.10 recommended)
- `pip` available

Install dependencies:

```
pip install -r requirements.txt
```

Run the demo UI:

```
uvicorn src.app:app --reload --port 8000 
```

```
streamlit run streamlit_app.py --server.port 8501
```

By default the app reads sample inputs from the `file/` folder: place a job description in `file/job_description.txt` and a resume in `file/resume_text.txt`, then use the UI to run the comparison.

## How it works (high level)
- Input: raw job description and resume text
- Processing: semantic embedding / matching to measure relevance
- Scoring: aggregate similarity metrics into a compatibility score
- Output: a numeric score and explanation; if configured, a generated cover letter tailored to the job description and candidate resume

## Project Structure
- `streamlit_app.py` — lightweight demo UI
- `src/app.py` — application entrypoints and orchestration
- `src/agent.py` — logic for scoring and cover-letter generation
- `src/tools.py` — helper utilities
- `src/graph.py` — (optional) graph or flow helpers
- `file/` — example inputs: `job_description.txt`, `resume_text.txt`

## Usage Notes
- The scoring and generation components may rely on third-party models or APIs; consult `requirements.txt` and `src/` for specifics.
- Tweak scoring thresholds or prompt templates inside `src/agent.py` to change cover-letter generation behavior.

## Contributing
Improvements are welcome. Open an issue or submit a PR with focused changes.

## License
This project is licensed under the MIT License — see [LICENSE](LICENSE) for the full text.

Copyright (c) 2026 Stephen Elufisan (Thedataboy)
