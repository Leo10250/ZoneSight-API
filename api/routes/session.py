from fastapi import APIRouter, HTTPException, Request, Response, Depends
from fastapi.responses import HTMLResponse
from html import escape
from urllib.parse import parse_qs
from pathlib import Path
from pydantic import BaseModel, SecretStr, Field
from core.access import COOKIE, Access


def trusted(request: Request, response: Response) -> Access:
    response.headers["Cache-Control"] = "no-store"
    access = request.app.state.access
    if not access.trusted(request):
        raise HTTPException(
            403, "Check allowed origins. Non-local access requires an API password."
        )
    return access


router = APIRouter(prefix="/session", tags=["session"])
API_VERSION = 1  # Increment for breaking dashboard protocol changes.


class SignIn(BaseModel):
    password: SecretStr = Field(max_length=1024)


@router.get("")
async def status(request: Request, access: Access = Depends(trusted)):
    return {
        "api_version": API_VERSION,
        "required": access.settings.API_PASSWORD is not None,
        "authenticated": access.active(request),
    }


def cookie(response: Response, request: Request, access: Access, token: str):
    secure = access.settings.SECURE_COOKIES or request.url.scheme == "https"
    response.set_cookie(
        COOKIE,
        token,
        httponly=True,
        secure=secure,
        samesite="none" if secure else "lax",
        max_age=access.lifetime if token else 0,
    )
    if secure:
        response.headers["set-cookie"] += "; Partitioned"


@router.post("")
async def login(
    data: SignIn,
    request: Request,
    response: Response,
    access: Access = Depends(trusted),
):
    if (
        access.settings.PAIRING_ORIGIN
        and request.headers.get("origin") == access.settings.PAIRING_ORIGIN
    ):
        raise HTTPException(403, "Approve this connection on your server")
    access.verify(
        data.password.get_secret_value(),
        request.client.host if request.client else "unknown",
    )
    cookie(response, request, access, access.issue())
    return {"authenticated": True}


@router.delete("")
async def logout(
    request: Request, response: Response, access: Access = Depends(trusted)
):
    access.logout(request)
    cookie(response, request, access, "")
    return {"authenticated": False}


def pairing(request: Request) -> Access:
    access = request.app.state.access
    settings = access.settings
    if (
        not settings.PAIRING_ORIGIN
        or settings.API_PASSWORD is None
        or not (settings.SECURE_COOKIES or request.url.scheme == "https")
    ):
        raise HTTPException(
            403,
            "Pairing requires HTTPS, API_PASSWORD and PAIRING_ORIGIN on the server.",
        )
    return access


def paired_origin(
    request: Request, response: Response, access: Access = Depends(pairing)
) -> Access:
    if request.headers.get("origin") != access.settings.PAIRING_ORIGIN:
        raise HTTPException(403, "This dashboard is not the configured pairing origin.")
    response.headers["Cache-Control"] = "no-store"
    return access


@router.post("/pair")
def start_pairing(request: Request, access: Access = Depends(paired_origin)):
    return access.pair(request.client.host if request.client else "unknown")


class Claim(BaseModel):
    token: SecretStr


@router.post("/claim")
def claim(
    data: Claim,
    request: Request,
    response: Response,
    access: Access = Depends(paired_origin),
):
    if not access.claim(data.token.get_secret_value()):
        return {"authenticated": False}
    cookie(response, request, access, access.issue())
    return {"authenticated": True}


def page(access: Access, message: str = "", success: bool = False, status: int = 200):
    markup = Path(__file__).with_name("connect.html").read_text(encoding="utf-8")
    markup = (
        markup.replace("{{origin}}", escape(access.settings.PAIRING_ORIGIN))
        .replace("{{message}}", escape(message))
        .replace("{{hidden}}", "hidden" if success else "")
    )
    return HTMLResponse(
        markup,
        status_code=status,
        headers={
            "Cache-Control": "no-store",
            "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'; style-src 'unsafe-inline'",
            "Referrer-Policy": "same-origin",
            "X-Frame-Options": "DENY",
        },
    )


@router.get("/connect", include_in_schema=False)
def connect(access: Access = Depends(pairing)):
    return page(access)


@router.post("/connect", include_in_schema=False)
async def approve(request: Request, access: Access = Depends(pairing)):
    # Only the server's own plain HTML form can approve an existing request.
    if (
        request.headers.get("origin") != "https://" + request.headers.get("host", "")
        or request.headers.get("content-type") != "application/x-www-form-urlencoded"
    ):
        raise HTTPException(403, "Approve this connection on the camera server")
    body = await request.body()
    if len(body) > 16384:
        raise HTTPException(413, "Form too large")
    fields = parse_qs(body.decode("utf-8", errors="replace"))
    try:
        access.verify(
            fields.get("password", [""])[0],
            request.client.host if request.client else "unknown",
        )
        access.approve(fields.get("code", [""])[0].upper().replace("-", "").strip())
    except HTTPException as exc:
        return page(access, str(exc.detail), status=exc.status_code)
    return page(access, "Connection approved. Return to your dashboard.", True)
