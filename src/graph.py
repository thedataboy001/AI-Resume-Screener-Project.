# src/graph.py
import json
from typing_extensions import TypedDict
from typing import Dict, Any

# from langchain.agents import create_agent

from langgraph.graph import StateGraph, END

from src.agent import (
    create_resume_agent,
    create_job_description_agent,
    create_matching_agent,
    create_advisory_agent,
    create_decision_agent,
)

# --- Helpers (same idea as before) ---

def _agent_text(resp: Dict[str, Any]) -> str:
    msgs = resp.get("messages", [])
    if not msgs:
        return ""
    last = msgs[-1]
    if isinstance(last, dict):
        return last.get("content", "") or ""
    return getattr(last, "content", "") or ""

# def _agent_json(resp: Dict[str, Any]) -> Dict[str, Any]:
#     text = _agent_text(resp).strip()
#     if text.startswith("```"):
#         text = text.strip("`").strip()
#         if text.lower().startswith("json\n"):
#             text = text[5:].strip()
#     try:
#         return json.loads(text)
#     except Exception:
#         return {}

import json
import re
from typing import Any, Dict

def _agent_json(response: Dict[str, Any]) -> Dict[str, Any]:
    text = _agent_text(response).strip()

    # Remove code fences if present
    if text.startswith("```"):
        text = text.strip("`").strip()
        if text.lower().startswith("json\n"):
            text = text[5:].strip()

    # 1) Try direct JSON first
    try:
        return json.loads(text)
    except Exception:
        pass

    # 2) Try: find a JSON object anywhere in the text
    # This handles: "Sure! Here is the JSON:\n{...}\nThanks!"
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        candidate = match.group(0)
        try:
            return json.loads(candidate)
        except Exception:
            return {}

    return {}


# --- State ---
class MatchState(TypedDict, total=False):
    resume_text: str
    job_description: str
    threshold: int

    parsed_resume: Dict[str, Any]
    parsed_job: Dict[str, Any]

    compatibility: Dict[str, Any]
    advisory: Dict[str, Any]

    result: Dict[str, Any]


# --- Agents (constructed once) ---
resume_agent = create_resume_agent()
job_agent = create_job_description_agent()
matching_agent = create_matching_agent()
advisory_agent = create_advisory_agent()
decision_agent = create_decision_agent()


def parse_resume_node(state: MatchState) -> MatchState:
    resp = resume_agent.invoke({
        "messages": [{"role": "user", "content": "Parse this resume and return ONLY valid JSON.\n\n" + state["resume_text"]}]
    })
    state["parsed_resume"] = _agent_json(resp)
    return state


def parse_job_node(state: MatchState) -> MatchState:
    resp = job_agent.invoke({
        "messages": [{"role": "user", "content": "Parse this job description and return ONLY valid JSON.\n\n" + state["job_description"]}]
    })
    state["parsed_job"] = _agent_json(resp)
    return state


def match_node(state: MatchState) -> MatchState:
    payload = {"parsed_resume": state.get("parsed_resume", {}), "parsed_job": state.get("parsed_job", {})}
    resp = matching_agent.invoke({
        "messages": [{"role": "user",
                      "content": (
                          "Calculate compatibility between the resume and job. "
                          "Return ONLY valid JSON with keys: "
                          "compatibility_score (0-100), overall_assessment, strengths, gaps, recommendations.\n\n"
                          + json.dumps(payload)
                      )}]
    })
    state["compatibility"] = _agent_json(resp)
    return state


def advisory_node(state: MatchState) -> MatchState:
    payload = {
        "parsed_resume": state.get("parsed_resume", {}),
        "parsed_job": state.get("parsed_job", {}),
        "compatibility_score": (state.get("compatibility", {}) or {}).get("compatibility_score", 0),
    }
    resp = advisory_agent.invoke({
        "messages": [{"role": "user",
                      "content": (
                          "Provide advisory feedback to improve alignment. "
                          "Return ONLY valid JSON with keys: quick_wins, resume_edits, skills_to_add, projects_to_add, interview_prep.\n\n"
                          + json.dumps(payload)
                      )}]
    })
    state["advisory"] = _agent_json(resp)
    return state


def decision_node(state: MatchState) -> MatchState:
    threshold = int(state.get("threshold", 20))
    compat = state.get("compatibility", {}) or {}
    score = compat.get("compatibility_score", 0) or 0

    result = {
        "parsed_resume": state.get("parsed_resume", {}),
        "parsed_job": state.get("parsed_job", {}),
        "compatibility_score": score,
        "compatibility_assessment": compat.get("overall_assessment", "Unknown"),
        "strengths": compat.get("strengths", []),
        "gaps": compat.get("gaps", []),
        "recommendations": compat.get("recommendations", []),
        "advisory_feedback": state.get("advisory", {}) or {},
        "meets_threshold": score >= threshold,
        "cover_letter_generated": False,
        "cover_letter": None,
    }

    if score >= threshold:
        payload = {"parsed_resume": state.get("parsed_resume", {}), "parsed_job": state.get("parsed_job", {})}
        resp = decision_agent.invoke({
            "messages": [{"role": "user",
                          "content": (
                              "Generate a tailored cover letter based on the resume and job description. "
                              "Return plain text only (no JSON).\n\n"
                              + json.dumps(payload)
                          )}]
        })
        result["cover_letter"] = _agent_text(resp)
        result["cover_letter_generated"] = True

    state["result"] = result
    return state


# --- Build graph ---
builder = StateGraph(MatchState)
builder.add_node("parse_resume", parse_resume_node)
builder.add_node("parse_job", parse_job_node)
builder.add_node("match", match_node)
builder.add_node("advisory", advisory_node)
builder.add_node("decision", decision_node)

builder.set_entry_point("parse_resume")
builder.add_edge("parse_resume", "parse_job")
builder.add_edge("parse_job", "match")
builder.add_edge("match", "advisory")
builder.add_edge("advisory", "decision")
builder.add_edge("decision", END)

graph = builder.compile()
