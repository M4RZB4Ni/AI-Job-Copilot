from pydantic import BaseModel, Field

class JobPostingRequest(BaseModel):
    text: str


class ExperienceMatch(BaseModel):
    requirement: str
    experience: str = Field(description="Relevant experience supported by the retrieved document text.")


class JobPostingAnalysis(BaseModel):
    role: str
    seniority: str
    key_requirements: list[str]
    red_flags: list[str]
    matching_experience: list[ExperienceMatch] = Field(
        max_length=3, description="Up to three requirement-to-experience matches supported by retrieved context.",
    )
    tailored_suggestions: list[str] = Field(
        max_length=3, description="Concise application suggestions based only on supported experience.",
    )
    gaps: list[str] = Field(
        max_length=10,
        description="Requirements not supported by retrieved evidence; this does not establish missing skills.",
    )
