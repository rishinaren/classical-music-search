# =============================================================================
# Streaming audio fetcher for the classical music search engine.
# =============================================================================

"""Fetch remote audio and hand it downstream in blocks.

Deliberately generic: it takes any HTTP(S) audio URL rather than hardcoding
archive.org. The corpus source moved once already during this project (the
Musopen collection on archive.org turned out to hold raw per-microphone session
stems rather than listenable recordings), and a fetcher tied to one host would
have had to be rewritten. Wikimedia Commons, a local file server or a different
archive collection all work unchanged.

Nothing is written to disk here. Blocks are yielded straight from the socket to
the audio lane, so a 40-minute track never exists as a local file in this node.
That is what keeps the corpus footprint at zero however large it grows.
"""

import json
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Iterator, List

BLOCK_SIZE = 256 * 1024

# archive.org rate-limits and occasionally 503s under load; a bare retry loop
# turns a transient blip into a failed ingest of an otherwise fine track.
RETRY_STATUS = {408, 429, 500, 502, 503, 504}

MIME_BY_EXTENSION = {
    '.mp3': 'audio/mpeg',
    '.flac': 'audio/flac',
    '.ogg': 'audio/ogg',
    '.oga': 'audio/ogg',
    '.wav': 'audio/wav',
    '.m4a': 'audio/mp4',
    '.aac': 'audio/aac',
    '.opus': 'audio/opus',
}


def guess_mime(url: str) -> str:
    lowered = url.lower().split('?')[0]
    for extension, mime in MIME_BY_EXTENSION.items():
        if lowered.endswith(extension):
            return mime
    return 'audio/mpeg'


def parse_requests(text: str) -> List[Dict[str, Any]]:
    """Turn the text lane payload into a list of fetch requests.

    Three accepted shapes, because the node is driven both by the ingest driver
    (which has full track metadata) and by hand during debugging (which does
    not):

      - a bare URL, one per line
      - a JSON object with a 'url' key, plus any extra fields to carry along
      - a JSON array of either of the above
    """
    value = (text or '').strip()
    if not value:
        return []

    if value[0] in '[{':
        try:
            data = json.loads(value)
        except json.JSONDecodeError:
            data = None
        if data is not None:
            items = data if isinstance(data, list) else [data]
            requests = []
            for item in items:
                if isinstance(item, str) and item.startswith(('http://', 'https://')):
                    requests.append({'url': item})
                elif isinstance(item, dict) and item.get('url'):
                    requests.append(dict(item))
            return requests

    return [
        {'url': line.strip()}
        for line in value.splitlines()
        if line.strip().startswith(('http://', 'https://'))
    ]


# Enough of the head to recognise a container. Anything that is not audio (an
# archive.org error page, an HTML interstitial) is rejected before it reaches
# ffmpeg, where it would only surface as "Invalid data found when processing
# input" against a temp filename with no clue which URL caused it.
AUDIO_MAGIC = (
    b'ID3',      # MP3 with an ID3v2 tag
    b'\xff\xfb', b'\xff\xf3', b'\xff\xf2',  # bare MPEG audio frame syncs
    b'fLaC',     # FLAC
    b'OggS',     # Ogg / Opus
    b'RIFF',     # WAV
    b'\x00\x00\x00',  # ISO-BMFF (m4a/mp4) box length prefix
)


def looks_like_audio(head: bytes) -> bool:
    if head.startswith(AUDIO_MAGIC):
        return True
    # ISO-BMFF: 4-byte size then 'ftyp'
    return len(head) >= 12 and head[4:8] == b'ftyp'


def fetch(url: str, timeout: int = 180, retries: int = 3, user_agent: str = 'classical-search/1.0') -> bytes:
    """Download the whole body, retrying transient failures. Returns the bytes.

    Buffered in memory ON PURPOSE, rather than yielded while downloading.

    The streaming version retried by restarting the transfer from byte zero —
    but a connection that dropped MID-stream had already handed blocks to the
    consumer, so the retry appended a second full copy to a partial first one.
    ffmpeg then rejected the concatenation with "Invalid data found when
    processing input", and roughly 15% of a 34-track run was lost this way.

    Retrying is only safe if nothing has been emitted yet, so nothing is
    emitted until the download has completed. A track is ~11-25 MB, so holding
    one in memory costs nothing and still writes nothing to disk.
    """
    last_error = None
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={'User-Agent': user_agent})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read()
            if not body:
                raise RuntimeError('empty body')
            if not looks_like_audio(body[:16]):
                # Not transient — retrying would fetch the same non-audio page.
                raise RuntimeError(
                    f'response is not audio (starts with {body[:12]!r}); '
                    'archive.org may have returned an error page'
                )
            return body
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code not in RETRY_STATUS:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last_error = exc

        if attempt < retries - 1:
            time.sleep(2 ** attempt)  # 1s, 2s, 4s

    raise RuntimeError(f'failed to fetch {url} after {retries} attempts: {last_error}')


def stream(url: str, timeout: int = 180, retries: int = 3, user_agent: str = 'classical-search/1.0') -> Iterator[bytes]:
    """Yield a fully-downloaded body in blocks, so the consumer sees it once."""
    body = fetch(url, timeout=timeout, retries=retries, user_agent=user_agent)
    for offset in range(0, len(body), BLOCK_SIZE):
        yield body[offset : offset + BLOCK_SIZE]
