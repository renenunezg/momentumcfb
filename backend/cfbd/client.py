import json
import logging
import os
import time
from pathlib import Path

import requests

from backend.config import CFBD_BASE_URL


class CFBDError(RuntimeError):
    pass


class CFBDUnavailable(CFBDError):
    """A server or gateway error outlasted the retries; the quota is unaffected."""


log = logging.getLogger(__name__)


class CFBDClient:
    def __init__(
        self,
        api_key: str | None = None,
        *,
        max_calls: int = 100,
        min_remaining: int = 40,
        usage_file: Path | None = None,
    ):
        key = api_key or os.getenv("CFBD_API_KEY")
        if not key:
            raise CFBDError("CFBD_API_KEY is not set")
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Bearer {key}"
        if max_calls < 1 or min_remaining < 0:
            raise ValueError(
                "CFBD call budget must be positive and reserve nonnegative"
            )
        self.max_calls = max_calls
        self.min_remaining = min_remaining
        self.usage_file = usage_file or (
            Path(os.environ["CFBD_USAGE_FILE"])
            if os.getenv("CFBD_USAGE_FILE")
            else None
        )
        self.calls_used = 0
        self.remaining: int | None = None
        # Set only by a response that carried no quota header; a request that
        # died before any response says nothing about the quota.
        self.quota_unreported = False
        self._planned_calls = 0
        if self.usage_file and self.usage_file.exists():
            usage = json.loads(self.usage_file.read_text())
            self.calls_used = int(usage["calls_used"])
            self.remaining = usage["remaining"]
            self.quota_unreported = usage.get(
                "quota_unreported", self.remaining is None and bool(self.calls_used)
            )

    def ensure_budget(self, estimated_calls: int) -> None:
        """Reserve a sequential job before its first useful quota-reading request.

        The first required response supplies the provider quota header; the
        remaining plan is checked against it before any subsequent request.
        Retries count against the same hard session limit as successful calls.
        """
        if estimated_calls < 0:
            raise ValueError("CFBD estimated calls cannot be negative")
        estimated_calls = max(estimated_calls, self._planned_calls)
        if not estimated_calls:
            return
        if self.calls_used + estimated_calls > self.max_calls:
            raise CFBDError(
                f"CFBD job needs {estimated_calls} calls with {self.calls_used} already "
                f"spent; session budget is {self.max_calls}. More than 100 calls "
                "requires explicit approval before increasing --max-calls."
            )
        if self.quota_unreported:
            raise CFBDError("CFBD response omitted X-CallLimit-Remaining; stopping")
        if (
            self.remaining is not None
            and self.remaining - estimated_calls < self.min_remaining
        ):
            raise CFBDError(
                f"CFBD job needs {estimated_calls} calls, provider has {self.remaining}; "
                f"preserving a {self.min_remaining}-call reserve"
            )
        self._planned_calls = estimated_calls
        log.info(
            "CFBD budget: estimated=%s spent=%s limit=%s remaining=%s reserve=%s",
            estimated_calls,
            self.calls_used,
            self.max_calls,
            self.remaining,
            self.min_remaining,
        )

    def _persist_usage(self) -> None:
        if self.usage_file:
            self.usage_file.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.usage_file.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(
                    {
                        "calls_used": self.calls_used,
                        "remaining": self.remaining,
                        "quota_unreported": self.quota_unreported,
                    }
                )
            )
            temporary.replace(self.usage_file)

    def extend_budget(self, additional_calls: int) -> None:
        """Budget a provider row-cap fallback before issuing extra requests."""
        self.ensure_budget(self._planned_calls + additional_calls)

    def get(
        self,
        path: str,
        params: dict | None = None,
        retries: int = 3,
        timeout: float = 60,
    ) -> list:
        data = self._get_json(path, params, retries, timeout)
        if not isinstance(data, list):
            raise CFBDError(f"GET {path} returned a non-list payload")
        return data

    def get_object(
        self,
        path: str,
        params: dict | None = None,
        retries: int = 3,
        timeout: float = 60,
    ) -> dict:
        """Object endpoints share the same budget, reserve and retry accounting."""
        data = self._get_json(path, params, retries, timeout)
        if not isinstance(data, dict):
            raise CFBDError(f"GET {path} returned a non-object payload")
        return data

    def _get_json(self, path, params, retries, timeout):
        if retries < 1:
            raise ValueError("retries must be positive")
        url = f"{CFBD_BASE_URL}{path}"
        for attempt in range(retries):
            self.ensure_budget(max(1, self._planned_calls))
            self.calls_used += 1
            # Persist attempts even if the request fails before a response.
            if self.remaining is not None:
                self.remaining -= 1
            self._persist_usage()
            try:
                resp = self.session.get(url, params=params, timeout=timeout)
            except (
                requests.exceptions.ChunkedEncodingError,
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
            ) as error:
                # Requests reads the body inside get(); a truncated, dropped or
                # slow response must be fetched again as a whole and still
                # costs an attempt.
                if attempt == retries - 1:
                    raise
                log.warning("GET %s failed (%s); retrying", path, type(error).__name__)
                time.sleep(10 * (attempt + 1))
                continue
            remaining = resp.headers.get("X-CallLimit-Remaining")
            # A gateway error page is answered in front of CFBD and carries no
            # quota header; it says nothing about the quota, so the count stands.
            if remaining is not None or resp.status_code < 500:
                try:
                    self.remaining = int(remaining) if remaining is not None else None
                except (TypeError, ValueError):
                    self.remaining = None
                self.quota_unreported = self.remaining is None
            self._persist_usage()
            if resp.status_code == 429:
                if attempt < retries - 1:
                    time.sleep(5 * (attempt + 1))
                    continue
                raise CFBDError(f"GET {path} rate limited after {retries} attempts")
            if resp.status_code >= 500:
                if attempt < retries - 1:
                    # Gateway errors clear within seconds; the call is idempotent.
                    time.sleep(10 * (attempt + 1))
                    continue
                raise CFBDUnavailable(
                    f"GET {path} returned {resp.status_code}: {resp.text[:200]}"
                )
            if resp.status_code != 200:
                raise CFBDError(
                    f"GET {path} returned {resp.status_code}: {resp.text[:200]}"
                )
            data = resp.json()
            self._planned_calls = max(0, self._planned_calls - 1)
            return data
        raise CFBDError(f"GET {path} failed after {retries} attempts")
