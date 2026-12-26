from typing import Annotated, Literal
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
    StringConstraints,
    field_validator,
    model_validator,
)

from services.geometry import Point, validate_polygon

Label = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)
]


class Zone(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    id: Label
    name: Label
    color: str = Field("#6095d4", pattern=r"^#[a-fA-F0-9]{6}$")
    kind: Literal["area", "line"] = "area"
    capacity: int | None = Field(None, ge=1, le=10000)
    points: tuple[Point, ...] = Field(min_length=2, max_length=100)

    @field_validator("points")
    @classmethod
    def validate_points(cls, pts: tuple[Point, ...]) -> tuple[Point, ...]:
        if not all(0 <= x <= 1 and 0 <= y <= 1 for x, y in pts):
            raise ValueError("Points must be normalized to 0..1")
        return pts

    @model_validator(mode="after")
    def validate_shape(self):
        if self.kind == "line":
            if (
                len(self.points) != 2
                or self.points[0] == self.points[1]
                or self.capacity is not None
            ):
                raise ValueError("A line needs two distinct endpoints and no capacity")
        elif len(self.points) < 3:
            raise ValueError("A zone needs at least three points")
        else:
            validate_polygon(self.points)
        return self


class Zones(RootModel):
    root: tuple[Zone, ...] = Field(max_length=100)

    @field_validator("root")
    @classmethod
    def unique_ids(cls, zones: tuple[Zone, ...]) -> tuple[Zone, ...]:
        if len({zone.id for zone in zones}) != len(zones):
            raise ValueError("Each zone must have a unique ID")
        return zones
