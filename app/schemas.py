from typing import Any, List, Literal, Optional
from pydantic import BaseModel, Field


StoryCategory = Literal[
    "politics",
    "sports",
    "art",
    "technology",
    "economy",
    "health",
    "entertainment",
    "science",
    "not_specified",
]

EntityType = Literal[
    "person-male",
    "person-female",
    "location",
    "organization",
    "event",
    "time",
    "quantity",
    "money",
    "product",
    "law",
    "disease",
    "artifact",
    "not_specified",
]


class Entity(BaseModel):
    entity_value: str = Field(..., description="The actual name or value of the entity.")
    entity_type: EntityType = Field(..., description="The type of recognized entity.")


class NewsDetails(BaseModel):
    story_title: str = Field(
        ...,
        min_length=5,
        max_length=300,
        description="A fully informative and SEO optimized title of the story.",
    )
    story_keywords: List[str] = Field(
        ...,
        min_length=1,
        description="Relevant keywords associated with the story.",
    )
    story_summary: List[str] = Field(
        ...,
        min_length=1,
        max_length=5,
        description="Summarized key points about the story (1-5 points).",
    )
    story_category: StoryCategory = Field(
        ...,
        description="Category of the news story.",
    )
    story_entities: List[Entity] = Field(
        ...,
        min_length=1,
        max_length=10,
        description="List of identified entities in the story.",
    )


class TranslatedStory(BaseModel):
    translated_title: str = Field(
        ...,
        min_length=5,
        max_length=300,
        description="Suggested translated title of the news story.",
    )
    translated_content: str = Field(
        ...,
        min_length=5,
        description="Translated content of the news story.",
    )


class ExtractRequest(BaseModel):
    story: str = Field(..., min_length=20, max_length=12000, description="Arabic news article text.")
    max_new_tokens: Optional[int] = Field(default=1024, ge=128, le=2048)


class TranslateRequest(BaseModel):
    story: str = Field(..., min_length=20, max_length=12000, description="Arabic news article text.")
    target_language: str = Field(default="English", min_length=2, max_length=40)
    max_new_tokens: Optional[int] = Field(default=1024, ge=128, le=2048)


class InferenceMetrics(BaseModel):
    latency_ms: float
    input_tokens: int
    output_tokens: int
    tokens_per_second: float


class InferenceResponse(BaseModel):
    task: Literal["extract", "translate"]
    data: Optional[dict[str, Any]] = None
    raw_output: str
    parsed_successfully: bool
    metrics: InferenceMetrics
