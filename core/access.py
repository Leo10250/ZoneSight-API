"""Password-gated, expiring operator sessions for HTTP and WebSocket clients."""

import secrets
import time
from dataclasses import dataclass
from collections import OrderedDict, deque
from ipaddress import ip_address
from threading import Lock

from fastapi import HTTPException, WebSocket, WebSocketException
from starlette.requests import HTTPConnection

from core.config import Settings

COOKIE = "zonesight_session"


@dataclass
class Pair:
    code: str
    client: str
    expires: float
    approved: bool = False


class Access:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.tokens: OrderedDict[str, float] = OrderedDict()
        self.pairs: dict[str, Pair] = {}
        self.failures: OrderedDict[str, deque[float]] = OrderedDict()
        self.lock = Lock()
        self.lifetime = settings.SESSION_HOURS * 3600

    def trusted(self, req: HTTPConnection) -> bool:
        origin = req.headers.get("origin")
        if isinstance(req, WebSocket) and not origin:
            return False
        if origin and origin not in self.settings.allowed_origins:
            return False
        if not origin and req.headers.get("sec-fetch-site") == "cross-site":
            return False
        if self.settings.API_PASSWORD is None:
            # Bind development access to loopback, including the HTTP Host.
            try:
                return (
                    req.client is not None
                    and ip_address(req.client.host).is_loopback
                    and req.url.hostname in {"localhost", "127.0.0.1", "::1"}
                )
            except ValueError:
                return False
        return True

    def active(self, req: HTTPConnection) -> bool:
        if self.settings.API_PASSWORD is None:
            return True
        token = req.cookies.get(COOKIE, "")
        with self.lock:
            return self.tokens.get(token, 0) > time.monotonic()

    def verify(self, password: str, client: str):
        secret = self.settings.API_PASSWORD
        if secret is None:
            raise HTTPException(409, "Local mode does not require sign-in")
        with self.lock:
            now = time.monotonic()
            recent = self.failures.setdefault(client, deque())
            while recent and recent[0] < now - 300:
                recent.popleft()
            if len(recent) >= 10:
                raise HTTPException(
                    429, "Too many attempts. Try again in five minutes."
                )
            if not secrets.compare_digest(
                secret.get_secret_value().encode(), password.encode()
            ):
                recent.append(now)
                if len(self.failures) > 1024:
                    self.failures.popitem(last=False)
                raise HTTPException(401, "Incorrect password")
            self.failures.pop(client, None)

    def issue(self) -> str:
        with self.lock:
            now = time.monotonic()
            token = secrets.token_urlsafe(32)
            while self.tokens and (
                len(self.tokens) >= 256 or next(iter(self.tokens.values())) <= now
            ):
                self.tokens.popitem(last=False)
            self.tokens[token] = now + self.lifetime
            return token

    def pair(self, client: str) -> dict:
        with self.lock:
            now = time.monotonic()
            self.pairs = {k: p for k, p in self.pairs.items() if p.expires > now}
            if (
                len(self.pairs) >= 128
                or sum(p.client == client for p in self.pairs.values()) >= 6
            ):
                raise HTTPException(
                    429, "Too many pairing attempts. Try again in two minutes."
                )
            token = secrets.token_urlsafe(32)
            code = "".join(
                secrets.choice("BCDFGHJKLMNPQRSTVWXYZ23456789") for _ in range(8)
            )
            self.pairs[token] = Pair(code, client, now + 120)
            return {"code": code, "token": token}

    def approve(self, code: str):
        with self.lock:
            pending = [
                p
                for p in self.pairs.values()
                if p.code == code and p.expires > time.monotonic()
            ]
            if len(pending) != 1 or pending[0].approved:
                raise HTTPException(
                    400, "Code expired or invalid. Request another code."
                )
            pending[0].approved = True

    def claim(self, token: str) -> bool:
        with self.lock:
            pair = self.pairs.get(token)
            if not pair or pair.expires <= time.monotonic():
                raise HTTPException(410, "Pairing expired. Request another code.")
            if pair.approved:
                del self.pairs[token]
                return True
            return False

    def logout(self, req: HTTPConnection):
        with self.lock:
            self.tokens.pop(req.cookies.get(COOKIE, ""), None)


async def authorize(req: HTTPConnection):
    access: Access = req.app.state.access
    allowed = access.trusted(req)
    if allowed and access.active(req):
        return
    if isinstance(req, WebSocket):
        raise WebSocketException(code=1008)
    if not allowed:
        raise HTTPException(
            403, "Check allowed origins. Non-local access requires an API password."
        )
    raise HTTPException(401, "Sign in to ZoneSight")
