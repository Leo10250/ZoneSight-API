import os
import threading
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from models.zone import Zones


class ConflictError(Exception):
    pass


def write_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


class ZoneStore:
    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        # Surface invalid files at startup. Never overwrite a corrupt layout with [].
        self.current = (
            Zones.model_validate_json(path.read_bytes()) if path.exists() else Zones([])
        )
        self.etag = self.version(self.current)

    @staticmethod
    def version(zones: Zones) -> str:
        return '"' + sha256(zones.model_dump_json().encode()).hexdigest() + '"'

    def snapshot(self) -> tuple[Zones, str]:
        with self.lock:
            return self.current, self.etag

    def replace(self, zones: Zones, expected: str | None = None) -> str:
        with self.lock:
            if expected is not None and expected != self.etag:
                raise ConflictError()
            write_atomic(self.path, zones.model_dump_json(indent=2))
            self.current, self.etag = zones, self.version(zones)
            return self.etag
