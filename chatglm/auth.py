import time
import httpx
from typing import Optional


class AuthManager:
    def __init__(self, account: dict, config: dict):
        self.name = account.get("name", "")
        self.token = account.get("token", "")
        self.refresh_token = account.get("refresh_token", "")
        self.device_id = account.get("device_id", "")
        self.user_id = account.get("user_id", "")
        self.cookies = account.get("cookies", {})
        self.enabled = account.get("enabled", True)
        self.config = config
        self._last_refresh = 0
        self._in_flight = 0
        self._max_inflight = config.get("runtime", {}).get("max_inflight_per_account", 2)

    def _create_http_client(self, timeout: int = 30) -> httpx.AsyncClient:
        proxy_cfg = self.config.get("proxy", {})
        if proxy_cfg.get("enabled", False):
            mode = proxy_cfg.get("mode", "http")
            proxy_url = proxy_cfg.get(mode) or proxy_cfg.get("http")
            if proxy_url:
                return httpx.AsyncClient(timeout=timeout, proxy=proxy_url)
        return httpx.AsyncClient(timeout=timeout)

    @property
    def is_valid(self) -> bool:
        return bool(self.token) or bool(self.cookies.get("chatglm_token"))

    def _effective_token(self) -> str:
        return self.token or self.cookies.get("chatglm_token", "")

    def _effective_refresh_token(self) -> str:
        return self.refresh_token or self.cookies.get("chatglm_refresh_token", "")

    def get_headers(self) -> dict:
        token = self._effective_token()
        if token:
            return {
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            }
        return {"Content-Type": "application/json"}

    def get_cookies_dict(self) -> dict:
        result = {}
        for k, v in self.cookies.items():
            if v:
                result[k] = v
        if self.token and "chatglm_token" not in result:
            result["chatglm_token"] = self.token
        if self.refresh_token and "chatglm_refresh_token" not in result:
            result["chatglm_refresh_token"] = self.refresh_token
        return result

    def get_cookie_header(self) -> str:
        parts = []
        for k, v in self.get_cookies_dict().items():
            parts.append(f"{k}={v}")
        return "; ".join(parts)

    async def refresh_token_if_needed(self) -> bool:
        refresh = self._effective_refresh_token()
        if not refresh:
            return False
        interval = self.config.get("runtime", {}).get("token_refresh_interval", 7200)
        if time.time() - self._last_refresh < interval:
            return False
        try:
            timeout = self.config.get("runtime", {}).get("request_timeout", 30)
            async with self._create_http_client(timeout) as client:
                resp = await client.post(
                    "https://chatglm.cn/api/user/refresh",
                    json={"refresh_token": refresh},
                    headers={"Content-Type": "application/json"},
                )
                if resp.status_code == 200:
                    data = resp.json()
                    new_token = data.get("access_token") or data.get("token")
                    new_refresh = data.get("refresh_token")
                    if new_token:
                        self.token = new_token
                    if new_refresh:
                        self.refresh_token = new_refresh
                    self._last_refresh = time.time()
                    return True
        except Exception:
            pass
        return False

    @property
    def available_slots(self) -> int:
        return max(0, self._max_inflight - self._in_flight)

    def serialize(self) -> dict:
        return {
            "name": self.name,
            "token": self.token,
            "refresh_token": self.refresh_token,
            "device_id": self.device_id,
            "user_id": self.user_id,
            "enabled": self.enabled,
        }
