import os
import json
from typing import Dict, Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

load_dotenv()

from src.agent import (
    create_resume_agent,
    create_job_description_agent,
    create_matching_agent,
    create_advisory_agent,
    create_decision_agent,
)

# -----------------------------
# Helpers
# -----------------------------

def _agent_text(response: Dict[str, Any]) -> str:
    """
    Extract the latest assistant text from a create_agent() response.
    """
    msgs = response.get("messages", [])
    if not msgs:
        return ""
    last = msgs[-1]

    # last can be dict-like or LangChain message object depending on versions
    if isinstance(last, dict):
        return last.get("content", "") or ""
    return getattr(last, "content", "") or ""


def _agent_json(response: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract assistant text and parse as JSON. Returns {} if parsing fails.
    """
    text = _agent_text(response).strip()

    # Common issue: model wraps JSON in ```json ... ```
    if text.startswith("```"):
        text = text.strip("`")
        # if it starts with "json\n", remove that prefix
        if text.lower().startswith("json\n"):
            text = text[5:].strip()

    try:
        return json.loads(text)
    except Exception:
        return {}


# -----------------------------
# Core System (no prints)
# -----------------------------

class ResumeJobMatcherSystem:
    def __init__(self, threshold: int = 20):
        self.threshold = threshold
        self.agents = {
            "resume_agent": create_resume_agent(),
            "job_agent": create_job_description_agent(),
            "matching_agent": create_matching_agent(),
            "advisory_agent": create_advisory_agent(),
            "decision_agent": create_decision_agent(),
        }

    def run(self, resume_text: str, job_description: str) -> Dict[str, Any]:
        # Step 1: Parse Resume
        resume_resp = self.agents["resume_agent"].invoke({
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Parse this resume and return ONLY valid JSON.\n\n"
                        f"{resume_text}"
                    ),
                }
            ]
        })
        parsed_resume = _agent_json(resume_resp)

        # Step 2: Parse Job Description
        job_resp = self.agents["job_agent"].invoke({
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Parse this job description and return ONLY valid JSON.\n\n"
                        f"{job_description}"
                    ),
                }
            ]
        })
        parsed_job = _agent_json(job_resp)

        # Step 3: Calculate Compatibility
        match_input = {"parsed_resume": parsed_resume, "parsed_job": parsed_job}

        match_resp = self.agents["matching_agent"].invoke({
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Calculate compatibility between the resume and job. "
                        "Return ONLY valid JSON with keys: "
                        "compatibility_score (0-100), overall_assessment, strengths, gaps, recommendations.\n\n"
                        f"{json.dumps(match_input)}"
                    ),
                }
            ]
        })
        compatibility_data = _agent_json(match_resp)
        score = compatibility_data.get("compatibility_score", 0) or 0

        # Step 4: Generate Advisory Feedback
        advisory_input = {
            "parsed_resume": parsed_resume,
            "parsed_job": parsed_job,
            "compatibility_score": score,
        }

        advisory_resp = self.agents["advisory_agent"].invoke({
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Provide advisory feedback to improve alignment. "
                        "Return ONLY valid JSON with keys: quick_wins, resume_edits, skills_to_add, projects_to_add, interview_prep.\n\n"
                        f"{json.dumps(advisory_input)}"
                    ),
                }
            ]
        })
        advisory_feedback = _agent_json(advisory_resp)

        # Step 5: Optional cover letter
        result: Dict[str, Any] = {
            "parsed_resume": parsed_resume,
            "parsed_job": parsed_job,
            "compatibility_score": score,
            "compatibility_assessment": compatibility_data.get("overall_assessment", "Unknown"),
            "strengths": compatibility_data.get("strengths", []),
            "gaps": compatibility_data.get("gaps", []),
            "recommendations": compatibility_data.get("recommendations", []),
            "advisory_feedback": advisory_feedback,
            "meets_threshold": score >= self.threshold,
            "cover_letter_generated": False,
            "cover_letter": None,
        }

        if score >= self.threshold:
            cover_resp = self.agents["decision_agent"].invoke({
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Generate a tailored cover letter based on the resume and job description. "
                            "Return plain text only (no JSON).\n\n"
                            f"{json.dumps(match_input)}"
                        ),
                    }
                ]
            })
            result["cover_letter"] = _agent_text(cover_resp)
            result["cover_letter_generated"] = True

        return result


# -----------------------------
# FastAPI for Vercel/AgentChat
# -----------------------------

app = FastAPI(title="Resume Job Matcher API", version="1.0.0")

# Create system once (reuse across requests)
DEFAULT_THRESHOLD = int(os.getenv("MATCH_THRESHOLD", "20"))
system = ResumeJobMatcherSystem(threshold=DEFAULT_THRESHOLD)


class MatchRequest(BaseModel):
    resume_text: str = Field(..., min_length=10)
    job_description: str = Field(..., min_length=10)
    threshold: int | None = Field(default=None, ge=0, le=100)


class MatchResponse(BaseModel):
    parsed_resume: Dict[str, Any]
    parsed_job: Dict[str, Any]
    compatibility_score: int
    compatibility_assessment: str
    strengths: list
    gaps: list
    recommendations: list
    advisory_feedback: Dict[str, Any]
    meets_threshold: bool
    cover_letter_generated: bool
    cover_letter: str | None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/match", response_model=MatchResponse)
def match(req: MatchRequest):
    # Allow per-request override of threshold
    if req.threshold is not None:
        local_system = ResumeJobMatcherSystem(threshold=req.threshold)
        result = local_system.run(req.resume_text, req.job_description)
    else:
        result = system.run(req.resume_text, req.job_description)

    # Basic guard: if parsing failed, surface it clearly
    if not result.get("parsed_resume") or not result.get("parsed_job"):
        # still return the result, but mark it as a 500 if you want strictness
        raise HTTPException(
            status_code=500,
            detail={
                "message": "Parsing failed or returned empty JSON. Check agent prompts and JSON-only constraints.",
                "result": result,
            },
        )

    return result