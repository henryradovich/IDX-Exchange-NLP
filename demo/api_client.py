"""Server-side client for the existing Week 10 API. No model downloads in the UI."""
from __future__ import annotations
from dataclasses import dataclass
from time import monotonic, perf_counter, sleep
from urllib.parse import urlsplit, quote
import requests
import os

class APIError(RuntimeError):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status

@dataclass(frozen=True)
class Reply:
    data: dict
    latency_ms: float
    cache: str
    request_id: str

class APIClient:
    def __init__(self, base_url, key='', *, transport=None, min_interval=.15):
        parsed = urlsplit(base_url)
        trusted_http_hosts = {
            '127.0.0.1',
            'localhost',
            '::1',
            'nlp-api',
        }

        internal_host = os.getenv(
            'NLP_INTERNAL_API_HOST', ''
        ).strip().lower()

        if internal_host:
            trusted_http_hosts.add(internal_host)

        if (
            parsed.scheme == 'http'
            and parsed.hostname not in trusted_http_hosts
        ):
            raise ValueError('Use HTTPS for a remote API.')
        self.base = base_url.rstrip('/')
        self.headers = {'Accept': 'application/json'}
        if key:
            self.headers['X-API-Key'] = key
        self.transport = transport or requests
        self.min_interval = min_interval
        self.last_start = -float('inf')

    def request(self, method, path, payload=None):
        # Sequential calls paced below the API's default 10 requests/second.
        # A shared IP may still be throttled by concurrent UI sessions.
        sleep(max(0, self.min_interval - (monotonic() - self.last_start)))
        start = perf_counter()
        for attempt in range(2):
            self.last_start = monotonic()
            try:
                r = self.transport.request(method, self.base + path, json=payload,
                    headers=self.headers, timeout=(5, 120), allow_redirects=False)
            except requests.RequestException as exc:
                raise APIError(f'API connection failed ({type(exc).__name__}). Check the API service and URL.') from exc
            if r.status_code == 429 and attempt == 0:
                try:
                    delay = max(1, min(5, float(r.headers.get('Retry-After', '1'))))
                except (ValueError, TypeError):
                    delay = 1
                sleep(delay)
                continue
            if not 200 <= r.status_code < 300:
                try:
                    detail = r.json().get('detail', 'Request failed')
                except (ValueError, AttributeError):
                    detail = 'Request failed (non-JSON response)'
                if isinstance(detail, list):
                    detail = '; '.join(str(x.get('msg', 'Invalid input')) for x in detail if isinstance(x, dict))
                # Avoid exposing server internals in public 5xx messages.
                if r.status_code >= 500:
                    detail = 'API unavailable. Check readiness, server logs, saved index and model files.'
                raise APIError(f'HTTP {r.status_code}: {detail}', r.status_code)
            try:
                data = r.json()
            except ValueError as exc:
                raise APIError('API returned invalid JSON.') from exc
            if not isinstance(data, dict):
                raise APIError('Unexpected API response; expected a JSON object.')
            return Reply(data, (perf_counter()-start)*1000, r.headers.get('X-Cache','—'), r.headers.get('X-Request-ID',''))
        raise APIError('Rate limit exceeded.', 429)

    def post(self, path, payload):
        return self.request('POST', path, payload)

    def get(self, path):
        return self.request('GET', path)

    def listing(self, listing_id):
        return self.get('/listings/' + quote(str(listing_id), safe=''))
