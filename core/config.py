from pathlib import Path

from pydantic import (
    AliasChoices,
    Field,
    field_validator,
    SecretStr,
    BaseModel,
    ConfigDict,
)
from pydantic_settings import BaseSettings, SettingsConfigDict


class CameraConfig(BaseModel):
    model_config = ConfigDict(
        extra="forbid", str_strip_whitespace=True, hide_input_in_errors=True
    )
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    name: str = Field(min_length=1, max_length=100)
    source: str = Field(min_length=1, repr=False)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
        hide_input_in_errors=True,
    )

    SOURCE: str = Field("0", min_length=1, repr=False)
    CAMERAS: list[CameraConfig] = Field(default_factory=list, max_length=16)
    API_PASSWORD: SecretStr | None = Field(None, max_length=1024)
    SESSION_HOURS: int = Field(12, ge=1, le=168)
    SECURE_COOKIES: bool = False
    PAIRING_ORIGIN: str = ""
    CAMERA_NAME: str = Field("Camera 1", min_length=1, max_length=100)
    IMG_SIZE: int = Field(640, ge=32, le=4096)
    CONF: float = Field(0.25, gt=0, le=1)
    STREAM_FPS: float = Field(20, gt=0, le=120)
    JPEG_QUALITY: int = Field(80, ge=1, le=100)
    USE_HALF_PRECISION: bool = Field(
        True, validation_alias=AliasChoices("USE_HALF_PRECISION", "HALF")
    )
    CAMERA_ID: str = Field("cam-1", pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    YOLO_WEIGHTS: str = "yolov8n.pt"
    ALLOW_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173"
    TRACK_EXPIRATION_TIME: float = Field(
        1.5,
        gt=0,
        le=60,
        validation_alias=AliasChoices("TRACK_EXPIRATION_TIME", "TRACK_MISS_TTL"),
    )
    FRAME_TIMEOUT: float = Field(5, gt=0, le=120)
    EVENTS_MAX: int = Field(200, ge=1, le=10000)
    OCCUPANCY_CLASSES: str = "person"
    ZONES_PATH: Path = Path("zones.json")
    DATA_DIR: Path = Path("data")
    RETENTION_DAYS: int = Field(30, ge=1, le=3650)
    SAMPLE_SECONDS: int = Field(5, ge=1, le=60)
    STORE_HEATMAP: bool = True
    RECORD_LIMIT_SECONDS: int = Field(300, ge=1, le=3600)
    RECORD_LIMIT_MB: int = Field(2048, ge=1, le=102400)

    @field_validator("OCCUPANCY_CLASSES")
    @classmethod
    def ensure_classes(cls, value: str) -> str:
        if not any(x.strip() for x in value.split(",")):
            raise ValueError("Set at least one occupancy class")
        return value

    @field_validator("API_PASSWORD", mode="before")
    @classmethod
    def parse_password(cls, value):
        return None if value == "" else value

    @field_validator("CAMERAS")
    @classmethod
    def unique_cameras(cls, items):
        if len({item.id.lower() for item in items}) != len(items):
            raise ValueError("Camera IDs must be unique")
        return items

    @field_validator("PAIRING_ORIGIN")
    @classmethod
    def pairing_origin(cls, value: str) -> str:
        from urllib.parse import urlsplit

        value = value.strip().rstrip("/")
        if value:
            origin = urlsplit(value)
            if (
                origin.scheme != "https"
                or not origin.hostname
                or origin.username is not None
                or origin.password is not None
                or origin.path
                or origin.query
                or origin.fragment
            ):
                raise ValueError("Set an HTTPS origin without a path or credentials")
        return value

    def camera_settings(self) -> list["Settings"]:
        if not self.CAMERAS:
            return [self]
        configs = [
            self.model_copy(
                update={
                    "CAMERAS": [],
                    "SOURCE": item.source,
                    "CAMERA_ID": item.id,
                    "CAMERA_NAME": item.name,
                    "ZONES_PATH": self.ZONES_PATH
                    if item.id == self.CAMERA_ID
                    else self.DATA_DIR / "zones" / (item.id + ".json"),
                }
            )
            for item in self.CAMERAS
        ]
        if len({item.ZONES_PATH.resolve() for item in configs}) != len(configs):
            raise ValueError(
                "Camera zone files must have distinct paths. Check ZONES_PATH and DATA_DIR."
            )
        return configs

    @property
    def source_is_index(self) -> bool:
        return self.SOURCE.isdigit()

    @property
    def allowed_origins(self) -> list[str]:
        return [
            o.strip().rstrip("/")
            for o in [
                *self.ALLOW_ORIGINS.split(","),
                self.PAIRING_ORIGIN if self.API_PASSWORD else "",
            ]
            if o.strip()
        ]

    @property
    def occupancy_classes_set(self) -> set[str]:
        return {s.strip() for s in self.OCCUPANCY_CLASSES.split(",") if s.strip()}


class ExplicitSettings(Settings):
    """Use only arguments and defaults for isolated demo and benchmark runs."""

    model_config = SettingsConfigDict(env_file=None)

    @classmethod
    def settings_customise_sources(cls, settings_cls, init_settings, **kwargs):
        return (init_settings,)
