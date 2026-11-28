"""Schema definitions for PW-Annotator events and plans."""

from typing import Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


EventType = Literal[
    "highlight",
    "underline",
    "circle",
    "box",
    "arrow",
    "write",
    "draw",
    "tick",
]


class Event(BaseModel):
    """An individual timed annotation event."""

    model_config = ConfigDict(extra="allow")

    id: str = Field(..., description="Unique event identifier")
    type: EventType = Field(..., description="Type of visual annotation")
    t_start: float = Field(..., description="Start timestamp in seconds")
    t_end: float = Field(..., description="End timestamp in seconds")
    bbox: List[float] = Field(
        ...,
        description="Bounding box [x1, y1, x2, y2] in original image pixel coordinates",
    )
    text: Optional[str] = Field(
        default=None, description="Optional text content for write/draw events"
    )
    color: str = Field(
        default="#FFE500",
        description="Stroke or fill color in hex format (e.g. #FFEB3B) or CSS name",
    )
    params: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional rendering parameters (e.g. stroke_width, alpha, angle)",
    )

    @model_validator(mode="before")
    @classmethod
    def populate_bbox(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "bbox" not in data and "resolved_bbox" in data:
                data["bbox"] = data["resolved_bbox"]
        return data

    @field_validator("bbox")
    @classmethod
    def validate_bbox(cls, v: List[float]) -> List[float]:
        if len(v) != 4:
            raise ValueError(f"Bounding box must contain exactly 4 numbers [x1, y1, x2, y2], got {len(v)}")
        x1, y1, x2, y2 = v
        if x1 < 0 or y1 < 0:
            raise ValueError(f"Bounding box coordinates must be non-negative, got x1={x1}, y1={y1}")
        if x2 <= x1:
            raise ValueError(f"Invalid bounding box: x2 ({x2}) must be strictly greater than x1 ({x1})")
        if y2 <= y1:
            raise ValueError(f"Invalid bounding box: y2 ({y2}) must be strictly greater than y1 ({y1})")
        return [float(c) for c in v]

    @model_validator(mode="after")
    def validate_timestamps(self) -> "Event":
        if self.t_start < 0:
            raise ValueError(f"t_start must be non-negative, got {self.t_start}")
        if self.t_end <= self.t_start:
            raise ValueError(
                f"t_end ({self.t_end}) must be strictly greater than t_start ({self.t_start})"
            )
        return self


class AnnotationPlan(BaseModel):
    """Container for a list of annotation events."""

    events: List[Event] = Field(default_factory=list, description="Ordered list of events")

    @classmethod
    def from_data(cls, data: Union[List[dict], dict]) -> "AnnotationPlan":
        """Parse either a list of event dicts or a dictionary containing {'events': [...]}."""
        if isinstance(data, list):
            return cls(events=[Event.model_validate(e) for e in data])
        elif isinstance(data, dict):
            if "events" in data:
                return cls.model_validate(data)
            else:
                return cls(events=[Event.model_validate(data)])
        raise ValueError(f"Unexpected data format for AnnotationPlan: {type(data)}")
