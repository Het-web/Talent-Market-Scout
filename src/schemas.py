"""Pydantic models the LLM must fill (structured output, never parsed free text)."""
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class RefinedRequest(BaseModel):
    role: str = Field(description="Specific job title to search, e.g. 'Software Engineer'")
    location: str = Field(description="City or region, e.g. 'Bangalore' or 'Texas'")
    seniority: Optional[str] = Field(None, description="e.g. 'junior', 'senior'; null if not given")
    remote: Optional[str] = Field(None, description="'remote', 'onsite' or 'hybrid'; null if not given")
    currency: Optional[str] = Field(None, description="ISO code like 'INR' ONLY if the user stated one")
    country: Optional[str] = Field(None, description="Two-letter lowercase Adzuna country code, or null")

    @field_validator("country")
    @classmethod
    def _lower(cls, v):
        return v.strip().lower() if isinstance(v, str) and v.strip() else None


class ClarityCheck(BaseModel):
    is_clear: bool = Field(description="True if the request can be searched as is")
    reason: str = Field(description="One sentence: why clear or unclear")
    questions: list[str] = Field(default_factory=list,
                                 description="1-3 short questions if unclear, else empty")
    refined_request: RefinedRequest
    assumptions: list[str] = Field(default_factory=list,
                                   description="Anything assumed, e.g. 'Texas = whole state'")

    @model_validator(mode="after")
    def _questions_when_unclear(self):
        # An "unclear" verdict with nothing to ask would stall the graph.
        if not self.is_clear and not self.questions:
            raise ValueError("questions must be non-empty when is_clear is false")
        return self


class SearchPlan(BaseModel):
    titles: list[str] = Field(description="1-4 title variants for the SAME job, exact role first")
    location: str = Field(description="Short place name for Adzuna 'where', e.g. 'Bangalore'")
    date_range: int = Field(30, description="Only postings from the last N days (7-60)")
    rationale: str = Field(description="One sentence: why these titles")


class BroadenSuggestion(BaseModel):
    titles: list[str] = Field(default_factory=list, description=(
        "1-3 broader or adjacent titles sharing most skills and pay, most similar first"))
    wider_location: str = Field("", description=(
        "A larger region in the SAME country containing the current location; "
        "'' if already a state/region or whole country"))
    rationale: str = Field("", description="One sentence")


class PostingFacts(BaseModel):
    ref: int = Field(description="The posting's number exactly as given in the input")
    relevance: Literal["exact", "adjacent", "irrelevant"] = Field(description=(
        "exact = same job as the requested role; adjacent = related role sharing most "
        "skills; irrelevant = different job that only matched a keyword"))
    skills: list[str] = Field(default_factory=list, description=(
        "Up to 10 concrete skills, tools, languages or certifications EXPLICITLY in the text"))
    pay_period: Literal["annual", "monthly", "daily", "hourly", "unknown"] = Field(
        "unknown", description="Salary period only if the text states it; else unknown")

class BatchFacts(BaseModel):
    items: list[PostingFacts]


Confidence = Literal["High", "Medium", "Low"]
OutlookRating = Literal["Favourable", "Competitive", "Hard to fill"]


class Insight(BaseModel):
    id: str
    text: str
    confidence: Confidence
    postings: int = Field(ge=0, description="Number of postings behind this insight")


class SalaryBand(BaseModel):
    currency: str
    p25: int
    median: int
    p75: int
    postings: int = Field(ge=0, description="Disclosed salaries behind the band")


class Recommendations(BaseModel):
    job_title: str
    salary_band: Optional[SalaryBand]
    salary_note: str
    top_skills: list[str]


class HiringOutlook(BaseModel):
    rating: OutlookRating
    reason: str


class RunNotes(BaseModel):
    data_source: str
    questions_asked: list[str]
    answers_given: list[str]
    postings_fetched: int
    postings_analysed: int
    analysis_basis: str
    retries_used: int
    api_calls: int
    llm_models_used: dict
    assumptions: list[str]
    log: list[str]


class Brief(BaseModel):
    role: str
    location: str
    generated_at: str
    summary: str
    caveats: list[str]
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes


class InsightText(BaseModel):
    id: str = Field(description="The fact id exactly as given")
    text: str = Field(description="One sentence for a client, numbers copied exactly")


class BriefProse(BaseModel):
    """The ONLY part of the brief the LLM writes."""
    summary: str = Field(description="2-3 sentences on the market for this role and location")
    insights: list[InsightText]


class ParsedRequest(BaseModel):
    """A free-text chat message turned into a request. Only what the user said."""
    role: str = Field("", description="Job title being hired for; '' if not stated")
    location: str = Field("", description="City/region/country; '' if not stated")
    country: Optional[str] = Field(None, description="Two-letter lowercase country code if clear")
    seniority: Optional[str] = Field(None, description="Only if stated")
    remote: Optional[str] = Field(None, description="'remote', 'onsite' or 'hybrid', only if stated")
    currency: Optional[str] = Field(None, description="ISO code, only if stated")
    days: Optional[int] = Field(None, description="Time window in days, only if stated")

    @field_validator("country")
    @classmethod
    def _lower(cls, v):
        return v.strip().lower() if isinstance(v, str) and v.strip() else None