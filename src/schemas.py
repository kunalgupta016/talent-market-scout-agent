"""Pydantic schemas for structured LLM outputs and normalized job data."""

from typing import Literal, Optional
from pydantic import BaseModel, Field


class HiringRequest(BaseModel):
    """Structured representation of the user's hiring request (Step 1)."""

    role: str = Field(description="Target job title or role, e.g., 'Data Analyst'")
    location: str = Field(description="Target city, region, or country, e.g., 'Bangalore'")
    seniority: Optional[str] = Field(
        default=None,
        description="Seniority level if specified, e.g., 'Junior', 'Mid', 'Senior', 'Lead'",
    )
    work_mode: Optional[Literal["remote", "onsite", "hybrid"]] = Field(
        default=None,
        description="Work arrangement if specified: remote, onsite, or hybrid",
    )
    currency: str = Field(
        default="USD",
        description="Preferred currency code for salary reporting, e.g., 'INR', 'USD', 'GBP'",
    )


class ClarityAssessment(BaseModel):
    """LLM decision on whether the hiring request needs clarification (Step 2)."""

    is_clear: bool = Field(
        description=(
            "True if role and location are specific enough to search jobs meaningfully; "
            "False if role is too broad (e.g. 'Engineer') or location is ambiguous (e.g. 'Texas')."
        )
    )
    reason: str = Field(description="Brief justification for why the request is clear or ambiguous.")
    questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="1 to 3 targeted clarifying questions if is_clear is False; empty list if True.",
    )


class SearchPlan(BaseModel):
    """Search parameters generated before calling the jobs API (Step 3)."""

    title_variants: list[str] = Field(
        min_length=1,
        max_length=5,
        description="1 to 5 job title search queries (primary role + common variants).",
    )
    location: str = Field(description="Normalized location string for the jobs API.")
    country_code: str = Field(
        default="in",
        description="2-letter ISO country code for Adzuna API, e.g., 'in', 'us', 'gb', 'ca'.",
    )
    max_days_old: int = Field(
        default=30,
        ge=1,
        le=90,
        description="Lookback window in days for job postings.",
    )
    target_postings: int = Field(
        default=50,
        ge=10,
        le=300,
        description="Target number of postings to gather before analysis.",
    )


class JobPosting(BaseModel):
    """Normalized job posting record stored in graph state."""

    id: str = Field(description="Unique posting ID from the source API (used for deduplication).")
    title: str
    company: str = Field(default="Unknown")
    location: str = Field(default="Unknown")
    created_at: Optional[str] = Field(default=None, description="ISO timestamp or date string.")
    description: str = Field(default="", description="Snippet or full job description.")
    salary_min_annual: Optional[float] = Field(
        default=None, description="Normalized annual minimum salary in target currency."
    )
    salary_max_annual: Optional[float] = Field(
        default=None, description="Normalized annual maximum salary in target currency."
    )
    currency: str = Field(default="USD")
    salary_is_predicted: bool = Field(default=False)
    url: Optional[str] = Field(default=None)


class SkillCount(BaseModel):
    """A normalized skill and how many postings mentioned it."""

    skill: str = Field(description="Canonical skill name (e.g., 'PostgreSQL' not 'Postgres').")
    count: int = Field(ge=1, description="Number of distinct postings mentioning this skill.")


class BatchAnalysis(BaseModel):
    """Structured analysis extracted from a single batch of postings (Step 4)."""

    batch_size: int = Field(ge=0, description="Number of postings analyzed in this batch.")
    top_employers: list[str] = Field(
        default_factory=list,
        description="Top hiring companies observed in this batch.",
    )
    recency_summary: str = Field(
        description="How recent the postings are in this batch (e.g., 'Mostly within last 14 days')."
    )
    skills: list[SkillCount] = Field(
        default_factory=list,
        description="Skills extracted, counted once per posting with spelling variants merged.",
    )
    notable_observations: list[str] = Field(
        default_factory=list,
        description="Any notable patterns in seniority, remote options, or pay transparency.",
    )


class Insight(BaseModel):
    """A single evidence-backed market finding with confidence tag (Step 5)."""

    category: Literal["demand", "compensation", "skills"]
    finding: str = Field(description="Specific, data-backed finding statement.")
    confidence: Literal["High", "Medium", "Low"] = Field(
        description=(
            "High: >= 20 supporting postings; Medium: 8-19 postings; Low: < 8 postings."
        )
    )
    supporting_postings: int = Field(
        ge=0, description="Exact count of postings backing this insight."
    )


class Recommendations(BaseModel):
    """Actionable hiring recommendations for the client (Step 5)."""

    suggested_job_title: str
    salary_band: str = Field(description="Recommended salary band with currency and period.")
    top_skills_to_lead: list[str] = Field(
        min_length=1,
        max_length=8,
        description="Top skills the job description should highlight first.",
    )


class RunNotes(BaseModel):
    """Audit trail of the agent run (Step 5)."""

    questions_asked: list[str] = Field(default_factory=list)
    answers_given: list[str] = Field(default_factory=list)
    postings_analysed: int = Field(ge=0)
    search_retries_used: int = Field(ge=0, le=2)
    assumptions: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Final structured Talent Market Brief (Step 5)."""

    role: str
    location: str
    summary: str = Field(description="2-3 sentence executive summary of the market.")
    insights: list[Insight] = Field(min_length=1)
    recommendations: Recommendations
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    hiring_outlook_reason: str = Field(
        description="One-line justification for the selected hiring outlook."
    )
    run_notes: RunNotes
