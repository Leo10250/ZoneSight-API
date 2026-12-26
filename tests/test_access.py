import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient
from pydantic import ValidationError
from starlette.websockets import WebSocketDisconnect

from app.main import create_app
from core.config import Settings
from models.metrics import Event, Metrics

ORIGIN = "https://viewer.example.org"


class AccessTests(unittest.TestCase):
    def test_reject_colliding_layout_paths(self):
        settings = self.settings(
            CAMERAS=[dict(id=key, source="0", name=key) for key in ["cam-1", "back"]]
        )
        settings.ZONES_PATH = settings.DATA_DIR / "zones" / "back.json"
        with self.assertRaisesRegex(ValueError, "distinct paths"):
            settings.camera_settings()

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def settings(self, **values):
        return Settings(
            _env_file=None,
            DATA_DIR=self.folder,
            ZONES_PATH=self.folder / "layout.json",
            ALLOW_ORIGINS=ORIGIN,
            **values,
        )

    def client(self, **values):
        app = create_app(self.settings(**values), worker=lambda c: None)
        self.app = app
        client = TestClient(
            app, base_url="https://server.example.org", headers={"Origin": ORIGIN}
        )
        self.addCleanup(client.__exit__, None, None, None)
        return client.__enter__()

    def test_default_remote_access_is_denied(self):
        client = self.client()
        for path in ["/session", "/health", "/cameras", "/events", "/video", "/zones"]:
            self.assertEqual(client.get(path).status_code, 403)
        app = create_app(self.settings(), worker=lambda c: None)
        with TestClient(
            app, base_url="http://outside.example.org", client=("127.0.0.1", 50000)
        ) as browser:
            self.assertEqual(browser.get("/cameras").status_code, 403)

    def test_session_protects_camera_data_and_streams(self):
        client = self.client(API_PASSWORD="sample secret")
        invalid = client.post("/session", json={"password": ["sample secret"]})
        self.assertEqual(invalid.status_code, 422)
        self.assertNotIn("sample secret", invalid.text)
        self.assertEqual(
            client.get("/session").json(),
            {"api_version": 1, "required": True, "authenticated": False},
        )
        for path in [
            "/health",
            "/events",
            "/zones",
            "/frame",
            "/video",
            "/recordings",
            "/cameras",
            "/analytics",
        ]:
            self.assertEqual(client.get(path).status_code, 401, path)
        with (
            self.assertRaises(WebSocketDisconnect),
            client.websocket_connect("wss://server.example.org/ws"),
        ):
            self.fail()
        result = client.post("/session", json={"password": "sample secret"})
        self.assertEqual(result.status_code, 200)
        for part in ["HttpOnly", "Secure", "Partitioned", "SameSite=none"]:
            self.assertIn(part, result.headers["set-cookie"])
        self.assertTrue(client.get("/session").json()["authenticated"])
        self.assertEqual(client.get("/zones").status_code, 200)
        self.assertEqual(
            client.post(
                "/cameras/cam-1/pause",
                headers={"Origin": "https://elsewhere.example.org"},
            ).status_code,
            403,
        )
        with client.websocket_connect("wss://server.example.org/ws") as stream:
            self.assertEqual(stream.receive_json()["status"], "starting")
            self.assertEqual(client.delete("/session").status_code, 200)
            with self.assertRaises(WebSocketDisconnect):
                stream.receive_json()
        self.assertEqual(client.get("/zones").status_code, 401)

    def test_session_timeout_and_failed_login_backoff(self):
        client = self.client(API_PASSWORD="example", SESSION_HOURS=1)
        client.post("/session", json={"password": "example"})
        with patch("core.access.time.monotonic", return_value=time.monotonic() + 3601):
            self.assertEqual(client.get("/cameras").status_code, 401)
        for _ in range(10):
            self.assertEqual(
                client.post("/session", json={"password": "wrong"}).status_code, 401
            )
        self.assertEqual(
            client.post("/session", json={"password": "wrong"}).status_code, 429
        )

    def test_pair_only_from_enabled_site_and_approve_at_server(self):
        client = self.client(API_PASSWORD="abc", PAIRING_ORIGIN=ORIGIN + "/")
        server = {"Origin": "https://server.example.org"}
        self.assertEqual(client.get("/session/connect").status_code, 200)
        self.assertEqual(
            client.post("/session", json={"password": "abc"}).status_code, 403
        )
        self.assertEqual(
            client.post(
                "/session/pair", headers={"Origin": "https://another.example.org"}
            ).status_code,
            403,
        )
        req = client.post("/session/pair").json()
        claim = {"token": req["token"]}
        self.assertEqual(
            client.post("/session/claim", json=claim).json(), {"authenticated": False}
        )
        form = {"code": req["code"], "password": "abc"}
        self.assertEqual(client.post("/session/connect", data=form).status_code, 403)
        self.assertEqual(
            client.post(
                "/session/connect", data={**form, "password": "wrong"}, headers=server
            ).status_code,
            401,
        )
        self.assertEqual(
            client.post("/session/connect", data=form, headers=server).status_code, 200
        )
        self.assertEqual(
            client.post("/session/claim", json=claim, headers=server).status_code, 403
        )
        self.assertEqual(client.get("/cameras").status_code, 401)
        self.assertEqual(
            client.post("/session/claim", json=claim).json(), {"authenticated": True}
        )
        self.assertEqual(client.get("/cameras").status_code, 200)
        self.assertEqual(client.post("/session/claim", json=claim).status_code, 410)

    def test_pair_expiry_and_disabled_by_default(self):
        client = self.client(API_PASSWORD="abc")
        self.assertEqual(client.post("/session/pair").status_code, 403)
        client = self.client(API_PASSWORD="abc", PAIRING_ORIGIN=ORIGIN)
        req = client.post("/session/pair").json()
        with patch("core.access.time.monotonic", return_value=time.monotonic() + 121):
            self.assertEqual(
                client.post("/session/claim", json={"token": req["token"]}).status_code,
                410,
            )
        with self.assertRaises(ValidationError):
            self.settings(PAIRING_ORIGIN="https://viewer.example.org/file")

    def test_isolation_and_controls(self):
        cameras = [
            {"id": "cam-1", "name": "Main", "source": "0"},
            {"id": "back", "name": "Back", "source": "rtsp://secret@example.org"},
        ]
        with self.assertRaises(ValidationError):
            self.settings(CAMERAS=[*cameras, dict(cameras[0], id="CAM-1")])
        client = self.client(CAMERAS=cameras, API_PASSWORD="abc")
        client.post("/session", json={"password": "abc"})
        registry = self.app.state.cameras
        self.assertEqual(list(registry), ["cam-1", "back"])
        self.assertNotIn("secret", client.get("/cameras").text)
        self.assertEqual(client.get("/events?camera=missing").status_code, 404)
        self.assertNotEqual(
            registry["back"].settings.ZONES_PATH, registry["cam-1"].settings.ZONES_PATH
        )
        now = time.time()
        cam = registry["back"]
        cam.publish(
            b"frame",
            Metrics(
                camera_id="back",
                status="live",
                ts=now,
                occupancy={"test": 3},
                inference_ms=11,
            ),
            [Event(type="entry", ts=now, track_id=8, zone="test")],
            time.monotonic(),
        )
        self.assertFalse(client.get("/events").json())
        self.assertEqual(len(client.get("/events?camera=back").json()), 1)
        self.assertEqual(client.get("/cameras").json()[1]["occupancy"], 3)
        self.assertEqual(client.get("/health?camera=back").json()["inference_ms"], 11)
        with client.websocket_connect("wss://server.example.org/ws?camera=back") as ws:
            self.assertEqual(ws.receive_json()["camera_id"], "back")
        self.assertEqual(client.post("/cameras/back/pause").json()["status"], "paused")
        self.assertEqual(client.get("/frame?camera=back").status_code, 503)
        self.assertEqual(client.get("/health").json()["status"], "starting")
        self.assertEqual(
            client.post("/cameras/back/resume").json()["status"], "starting"
        )
        self.assertEqual(client.get("/frame?camera=back").status_code, 503)
