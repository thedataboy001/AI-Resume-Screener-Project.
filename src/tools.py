from dotenv import load_dotenv
load_dotenv()

import numpy as np
import json

from langchain.tools import tool
from typing import List, Optional, Dict, Any
from pydantic import BaseModel


from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings

# Import Tavily client if using URL fetching
try:
    from tavily import TavilyClient
except ImportError:
    TavilyClient = None


class ParsedResume(BaseModel):
    skills: List[str]
    experience: List[str]
    education: List[str]
    certifications: Optional[List[str]] = None
    projects: Optional[List[str]] = None
    name: Optional[str] = None
    contact: Optional[str] = None

class ParsedJobDescription(BaseModel):
    required_skills: List[str]
    preferred_skills: List[str]
    responsibilities: List[str]
    qualifications: List[str]
    certifications: Optional[List[str]] = None
    experience_requirements: Optional[str] = None
    education_requirements: Optional[str] = None

class MatchAnalysis(BaseModel):
    compatibility_score: int
    skill_match_percentage: float
    experience_match_percentage: float
    education_match_percentage: float
    overall_match: str  # "Excellent", "Good", "Fair", "Poor"

class AdvisoryFeedback(BaseModel):
    strengths: List[str]
    gaps: List[str]
    suggestions: List[str]
    critical_missing: List[str]

class CoverLetterRequest(BaseModel):
    request_cover_letter: bool = False
    tone: Optional[str] = "professional"
    length: Optional[str] = "standard"
    specific_points: Optional[List[str]] = None


# 1. Resume Parser Tool
@tool
def parse_resume(resume_text: str) -> ParsedResume:
    """Parse resume text into structured format."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    prompt = f"""
    Extract structured data from the resume. Return valid JSON with these fields:
    - skills: List of technical and soft skills
    - experience: List of work experience entries with details
    - education: List of educational qualifications
    - certifications: List of certifications (if any)
    - projects: List of relevant projects (if any)
    - name: Candidate name
    - contact: Contact information
    
    Resume:
    {resume_text}
    """
    
    return llm.with_structured_output(ParsedResume).invoke(prompt)

# 2. Job Description Parser Tool
tavily_client = TavilyClient()

def fetch_job_description_from_url(url: str) -> str:
    """
    Fetch and extract job description text from a job posting URL.
    """
    response = tavily_client.search(
        query=url,
        include_raw_content=True,
        max_results=1
    )

    if not response or "results" not in response:
        raise ValueError("Unable to fetch job description.")

    # Raw webpage text
    content = response["results"][0].get("raw_content", "")
    
    return content


def parse_job_description(job_description: str) -> ParsedJobDescription:
    """Extract structured data from a job description."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    prompt = f"""
    Extract structured data from the job description. Return valid JSON with:
    - required_skills: Mandatory technical and soft skills
    - preferred_skills: Nice-to-have skills
    - responsibilities: Key job responsibilities
    - qualifications: Required qualifications
    - certifications: Required certifications
    - experience_requirements: Years and type of experience needed
    - education_requirements: Educational requirements
    
    Job Description:
    {job_description}
    """
    
    return llm.with_structured_output(ParsedJobDescription).invoke(prompt)

@tool
def parse_job(job_description: str) -> ParsedJobDescription:
    """
    Parse a job description from either a URL or plain text.
    
    Args:
        job_description: The full job description text
    
    Returns:
        Structured job description with skills and responsibilities
    """
    # Check if input is a URL
    if job_description.startswith("http://") or job_description.startswith("https://"):
        job_text = fetch_job_description_from_url(job_description)
    else:
        job_text = job_description

    return parse_job_description(job_text)

# 3. Embedding-based Matching Tool
class EmbeddingMatcher:
    def __init__(self):
        # self.embeddings = HuggingFaceEmbeddings(
        #     model_name="sentence-transformers/all-MiniLM-L6-v2",
        #     model_kwargs={'device': 'cpu'},
        #     encode_kwargs={'normalize_embeddings': True}
        # )
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    
    def calculate_similarity(self, text1: str, text2: str) -> float:
        """Calculate cosine similarity between two texts."""
        emb1 = self.embeddings.embed_query(text1)
        emb2 = self.embeddings.embed_query(text2)
        return np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
    
    def skill_match_score(self, resume_skills: List[str], job_skills: List[str]) -> float:
        """Calculate match score between resume and job skills."""
        if not job_skills:
            return 0.0
        
        matches = 0
        for job_skill in job_skills:
            best_match = 0.0
            for resume_skill in resume_skills:
                similarity = self.calculate_similarity(job_skill, resume_skill)
                if similarity > 0.7:  # Threshold
                    best_match = max(best_match, similarity)
            matches += best_match
        
        return matches / len(job_skills)

@tool
def calculate_compatibility_score(
    parsed_resume: Dict[str, Any],
    parsed_job: Dict[str, Any]
) -> Dict[str, Any]:
    """Calculate compatibility score between resume and job description."""
    matcher = EmbeddingMatcher()
    
    # Extract skills
    resume_skills = parsed_resume.get('skills', [])
    job_required_skills = parsed_job.get('required_skills', [])
    job_preferred_skills = parsed_job.get('preferred_skills', [])
    
    # Calculate scores
    required_skill_score = matcher.skill_match_score(resume_skills, job_required_skills)
    preferred_skill_score = matcher.skill_match_score(resume_skills, job_preferred_skills)
    
    # Weighted total score
    total_score = (required_skill_score * 0.7 + preferred_skill_score * 0.3) * 100
    
    return {
        "compatibility_score": int(total_score),
        "required_skill_match": float(required_skill_score * 100),
        "preferred_skill_match": float(preferred_skill_score * 100),
        "overall_assessment": "Excellent" if total_score >= 80 else 
                              "Good" if total_score >= 60 else 
                              "Fair" if total_score >= 40 else "Poor"
    }

# 4. Advisory Tool
@tool
def provide_advisory_feedback(
    parsed_resume: Dict[str, Any],
    parsed_job: Dict[str, Any],
    compatibility_score: int
) -> Dict[str, Any]:
    """Provide advisory feedback on gaps and improvements."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
    
    prompt = f"""
    Based on the resume, job description, and compatibility score of {compatibility_score}%, 
    provide constructive feedback:
    
    1. List 3-5 key strengths from the resume
    2. Identify 3-5 critical gaps compared to the job requirements
    3. Provide 3-5 actionable suggestions for improvement
    4. Note any critical missing requirements
    
    Resume Summary:
    {json.dumps(parsed_resume, indent=2)}
    
    Job Description Summary:
    {json.dumps(parsed_job, indent=2)}
    
    Return valid JSON with: strengths, gaps, suggestions, critical_missing
    """
    
    response = llm.invoke(prompt)
    try:
        return json.loads(response.content)
    except:
        return {
            "strengths": ["Strong technical background"],
            "gaps": ["Missing specific experience"],
            "suggestions": ["Gain relevant certifications"],
            "critical_missing": []
        }
    
# 5. Cover Letter Generator Tool
@tool
def generate_cover_letter(
    parsed_resume: Dict[str, Any],
    parsed_job: Dict[str, Any],
    custom_instructions: Optional[str] = None
) -> str:
    """Generate a tailored cover letter based on resume and job description."""
    llm = ChatOpenAI(model="gpt-4o", temperature=0.7)
    
    prompt = f"""
    Write a professional cover letter that:
    1. Addresses the key requirements from the job description
    2. Highlights relevant experience and skills from the resume
    3. Shows enthusiasm for the position
    4. Maintains professional tone
    5. Is approximately 300-400 words
    
    Resume Information:
    {json.dumps(parsed_resume, indent=2)}
    
    Job Requirements:
    {json.dumps(parsed_job, indent=2)}
    
    Additional Instructions: {custom_instructions or 'None'}
    
    Write the cover letter in proper business letter format.
    """
    
    return llm.invoke(prompt).content

