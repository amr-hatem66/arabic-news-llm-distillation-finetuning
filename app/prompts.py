import json
from typing import List, Dict

from app.schemas import NewsDetails, TranslatedStory

SFT_SYSTEM_MESSAGE = "\n".join(
    [
        "You are a professional NLP data parser.",
        "Follow the provided `Task` by the user and the `Output Scheme` to generate the `Output JSON`.",
        "Do not generate any introduction or conclusion.",
    ]
)


def build_extraction_messages(story: str) -> List[Dict[str, str]]:
    """Build chat messages matching the exact LLaMA-Factory SFT training format for extraction."""
    schema_str = json.dumps(NewsDetails.model_json_schema(), ensure_ascii=False)
    user_content = "\n".join(
        [
            "# Story:",
            story.strip(),
            "# Task:",
            "Extrat the story details into a JSON.",
            "# Output Scheme:",
            schema_str,
            "",
            "# Output JSON:",
            "```json",
        ]
    )
    return [
        {"role": "system", "content": SFT_SYSTEM_MESSAGE},
        {"role": "user", "content": user_content},
    ]


def build_translation_messages(story: str, target_language: str = "English") -> List[Dict[str, str]]:
    """Build chat messages matching the exact LLaMA-Factory SFT training format for translation."""
    schema_str = json.dumps(TranslatedStory.model_json_schema(), ensure_ascii=False)
    user_content = "\n".join(
        [
            "# Story:",
            story.strip(),
            "# Task:",
            f"Translate the story into {target_language.strip()} as a JSON.",
            "# Output Scheme:",
            schema_str,
            "",
            "# Output JSON:",
            "```json",
        ]
    )
    return [
        {"role": "system", "content": SFT_SYSTEM_MESSAGE},
        {"role": "user", "content": user_content},
    ]
