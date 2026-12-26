import sqlite3
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from core.config import Settings
from models.metrics import Event
from models.zone import Zones
from services.history import History


class HistoryTests(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.settings = Settings(_env_file=None, DATA_DIR=Path(d.name))
        self.history = History(self.settings)
        self.zones = Zones.model_validate(
            [{"id": "a", "name": "Lobby", "points": [[0, 0], [1, 0], [0, 1]]}]
        )
        self.now = int(time.time())

    def write(self):
        return self.history.record(
            [
                Event(ts=self.now, type="entry", zone="a", track_id=4),
                Event(
                    ts=self.now,
                    type="transfer",
                    zone="b",
                    from_zone="a",
                    track_id=4,
                    dwell_s=2,
                ),
                Event(
                    ts=self.now + 1,
                    type="exit",
                    zone="b",
                    from_zone="b",
                    track_id=4,
                    dwell_s=1,
                ),
            ],
            self.zones,
        )

    def test_reopen_cursor_filters_and_camera_isolation(self):
        written = self.write()
        self.assertEqual(written[0].zone_name, "Lobby")
        self.assertEqual(written[1].from_name, "Lobby")
        self.assertEqual(self.history.zone_options(), {"a": "Lobby"})
        history = History(self.settings)
        self.assertEqual(history.events(1), [written[2]])
        self.assertEqual(history.events(5, before_id=written[2].id), written[1::-1])
        self.assertEqual(history.events(5, zone="a", kind="transfer"), [written[1]])
        self.assertEqual(
            history.events(5, start=self.now, end=self.now + 1), written[1::-1]
        )
        other = History(self.settings.model_copy(update={"CAMERA_ID": "different"}))
        self.assertEqual(other.events(10), [])

    def test_retention(self):
        self.now -= 86400 * 31
        self.write()
        self.assertEqual(History(self.settings).events(5), [])

    def test_failed_transaction_retries(self):
        with (
            patch.object(self.history, "connect", side_effect=sqlite3.OperationalError),
            self.assertLogs("services.history"),
        ):
            self.write()
        self.assertFalse(self.history.ok)
        self.assertEqual(self.history.events(10), [])
        self.history.retry_at = 0
        self.history.record([], self.zones)
        self.assertEqual(len(self.history.events(10)), 3)
        self.assertTrue(self.history.ok)

    def test_expired_data_from_removed_camera_is_purged(self):
        self.now -= 86400 * 31
        self.write()
        with self.history.connect() as db:
            db.execute(
                "INSERT INTO positions VALUES('removed',?,'a',1,2,1)", (self.now,)
            )
            db.execute(
                "INSERT INTO observations VALUES('removed',?,'a',1,1,1)", (self.now,)
            )
        remaining = History(self.settings.model_copy(update={"CAMERA_ID": "remaining"}))
        with remaining.connect() as db:
            for table in ("events", "observations", "positions"):
                self.assertEqual(
                    db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0], 0
                )
