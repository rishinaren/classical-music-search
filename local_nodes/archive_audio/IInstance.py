# =============================================================================
# Per-object lane handling for the streaming audio fetch node.
# =============================================================================

import json

from rocketlib import AVI_ACTION, Entry, IInstanceBase, debug, monitorStatus, warning

from .IGlobal import IGlobal
from .fetcher import guess_mime, parse_requests, stream

# Marker on our BEGIN payload so a consumer can tell our JSON header apart from
# arbitrary bytes another producer might send.
#
# We carry the track metadata ourselves rather than using ai.common.avi.
# descriptor: that module exists on the repo's development branch but NOT in
# released engines (3.3.1 ships ai/common/avi/ with audio, frame and reader
# only), and importing it fails the whole pipeline at load time. The BEGIN
# buffer is delivered to the consumer either way, so a small JSON header is
# both sufficient and portable across engine versions.
STREAM_HEADER = 'classical-search/audio-stream'


class IInstance(IInstanceBase):
    """Streams remote audio onto the audio lane.

    text -> audio. Each URL on the text lane becomes one AVI stream
    (BEGIN / WRITE* / END) carrying the raw encoded bytes. Format normalisation
    is deliberately NOT done here -- clap_embed already runs everything through
    ffmpeg to 48 kHz mono, and doing it twice would mean decoding, re-encoding
    and decoding again for no gain.

    The BEGIN payload carries a descriptor stamped with the source URL so a
    retrieved chunk can be played back. The C++ engine builds the authoritative
    descriptor, so this is enrichment rather than a guarantee; clap_embed
    resolves the URL defensively from several places.
    """

    IGlobal: IGlobal

    def open(self, obj: Entry):
        self._sent = 0

    def writeText(self, text: str):
        requests = parse_requests(text)
        if not requests:
            debug('    archive_audio: no URLs found on the text lane')
            return

        for index, request in enumerate(requests, 1):
            url = request['url']
            monitorStatus('Fetching audio', f'{index}/{len(requests)}')
            try:
                self._stream_one(url, request)
                self._sent += 1
            except Exception as exc:
                # One bad URL should not abandon the rest of the batch: a
                # 300-track ingest failing on track 4 would waste the run.
                warning(f'archive_audio: skipping {url}: {exc}')
        monitorStatus('')

    def _stream_one(self, url: str, request: dict):
        mime = request.get('mime') or guess_mime(url)

        header = {
            'header': STREAM_HEADER,
            'source_url': url,
            'source_mime': mime,
            # Carried through so downstream metadata and the description LLM
            # can cite the actual recording rather than just a URL.
            'track_title': request.get('track_title'),
            'album_title': request.get('album_title'),
            'creators': request.get('creators'),
            'year': request.get('year'),
            'source_item': request.get('source_item'),
        }
        payload = json.dumps({k: v for k, v in header.items() if v is not None}).encode('utf-8')

        self.instance.writeAudio(AVI_ACTION.BEGIN, mime, payload)
        total = 0
        try:
            for block in stream(
                url,
                timeout=self.IGlobal.timeout,
                retries=self.IGlobal.retries,
                user_agent=self.IGlobal.user_agent,
            ):
                self.instance.writeAudio(AVI_ACTION.WRITE, mime, block)
                total += len(block)
        finally:
            # END must be sent even on failure, or the consumer is left holding
            # a half-open stream and its scratch buffer is never released.
            self.instance.writeAudio(AVI_ACTION.END, mime)
        debug(f'    archive_audio: streamed {total / 1e6:.1f} MB from {url}')

    def close(self):
        if self._sent:
            debug(f'    archive_audio: {self._sent} track(s) streamed')
