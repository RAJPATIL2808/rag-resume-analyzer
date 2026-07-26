import json
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.2
)


def generate_analysis(job_description, relevant_chunks):

    print("LLM STEP 1: Creating context...")

    context = "\n\n".join(relevant_chunks)

    prompt = f"""
You are an AI Resume Analyzer.

Analyze the candidate's resume based ONLY on the provided resume context
and the job description.

JOB DESCRIPTION:
{job_description}

RESUME CONTEXT:
{context}

Return ONLY valid JSON.

Use exactly this structure:

{{
    "ats_score": 0,
    "resume_match_score": 0,
    "matched_skills": [],
    "missing_skills": [],
    "ai_feedback": ""
}}

Rules:
- ats_score must be a number from 0 to 100.
- resume_match_score must be a number from 0 to 100.
- matched_skills must contain skills clearly supported by the resume context.
- missing_skills must contain important skills from the job description that are not supported by the resume context.
- Do not invent skills or experience.
- ai_feedback should be concise and practical.
"""

    print("LLM STEP 2: Sending request to Gemini...")

    response = llm.invoke(prompt)

    print("LLM STEP 3: Gemini response received")

    content = response.content

    print("LLM STEP 4: Processing response...")

    # काही versions मध्ये content list स्वरूपात येऊ शकतो
    if isinstance(content, list):
        content = "".join(
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in content
        )

    content = content.strip()

    # Markdown code block remove करणे
    if content.startswith("```"):
        content = content.replace("```json", "")
        content = content.replace("```", "")
        content = content.strip()

    print("LLM STEP 5: Converting response to JSON...")

    analysis = json.loads(content)

    print("LLM STEP 6: JSON successfully created")

    return analysis