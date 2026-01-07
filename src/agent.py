from dotenv import load_dotenv
load_dotenv()

from src.tools import (
    parse_resume,
    parse_job,
    calculate_compatibility_score,
    provide_advisory_feedback,
    generate_cover_letter)

from langchain.agents import create_agent

from langchain_openai import ChatOpenAI

# 1. Resume Agent
def create_resume_agent():
    """Agent responsible for parsing and analyzing resumes."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    tools = [parse_resume]
    
    system_prompt = """You are a Resume Analysis Agent. Your tasks:
        1. Parse resume text into structured format
        2. Extract skills, experience, education, certifications
        3. Format the output for easy processing by other agents
        """

    agent = create_agent(model=llm, tools=tools, system_prompt=system_prompt)
    return agent


# 2. Job Description Agent
def create_job_description_agent():
    """Agent responsible for parsing job descriptions."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    tools = [parse_job]
    
    system_prompt = """You are a Job Description Analysis Agent. Your tasks:
        1. Parse job description text into structured format
        2. Extract required skills, responsibilities, qualifications
        3. Identify key requirements and preferences
        """

    agent = create_agent(model=llm, tools=tools, system_prompt=system_prompt)
    return agent

#3. Matching Agent
def create_matching_agent():
    """Agent responsible for calculating compatibility scores."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    tools = [calculate_compatibility_score]
    
    prompt = """You are a Matching Agent. Your tasks:
        1. Calculate compatibility scores between resume and job description
        2. Use semantic matching for skills
        3. Provide detailed breakdown of match percentages
        4. Return structured compatibility assessment
        """
    
    agent = create_agent(model=llm, tools=tools, system_prompt=prompt)
    return agent

# 4. Advisory Agent
def create_advisory_agent():
    """Agent responsible for providing improvement suggestions."""
    llm = ChatOpenAI(model="gpt-4o", temperature=0.3)
    
    tools = [provide_advisory_feedback]
    
    system_prompt = """You are a Career Advisory Agent. Your tasks:
        1. Analyze gaps between resume and job requirements
        2. Provide constructive feedback for improvement
        3. Highlight strengths
        4. Suggest actionable steps to improve compatibility
        """

    agent = create_agent(model=llm, tools=tools, system_prompt=system_prompt)
    return agent

#5. Decision Agent
def create_decision_agent():
    """Agent responsible for making decisions about cover letters."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    tools = [generate_cover_letter]
    
    system_prompt = """You are a Decision Agent. Your tasks:
        1. Check if compatibility score meets threshold (default: 60%)
        2. If score meets threshold, ask user if they want a cover letter
        3. Generate cover letter if requested
        4. Handle user decisions
        """

    agent = create_agent(model=llm, tools=tools, system_prompt=system_prompt)
    return agent