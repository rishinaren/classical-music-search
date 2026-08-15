# =============================================================================
# Per-object lane handling for the CLAP embedding node.
# =============================================================================

import json
import os
import tempfile
from typing import Any, Dict, List

from rocketlib import AVI_ACTION, Entry, IInstanceBase, debug, monitorStatus
from ai.common.schema import Doc, DocMetadata

from .IGlobal import IGlobal

# Matches the header archive_audio writes on BEGIN. We parse it ourselves
# rather than using ai.common.avi.descriptor, which is absent from released
# engines (3.3.1 ships avi/ with audio, frame and reader only) and would fail
# the pipeline at import time.
STREAM_HEADER = 'classical-search/audio-stream'

# A track's chunks are written in ONE call, deliberately.
#
# Vector stores here treat a write as "replace everything for this objectId":
# the Pinecone node deletes existing chunks for an objectId before writing the
# incoming ones, which makes re-ingest idempotent. Every chunk of a track
# shares one objectId, so flushing in batches meant each batch deleted the
# previous batch. A 153-chunk track flushed at 64/128/153 landed exactly 25
# vectors -- only the final partial batch survived, and silently.
#
# Buffering a whole track is cheap: 153 chunks x 512 floats is well under a
# megabyte.



def sanitise_metadata(metadata) -> None:
    """Coerce metadata into the only shapes a vector store will accept.

    Pinecone rejects the ENTIRE upsert if any value is not a string, number,
    boolean or list of strings. Two distinct violations bit this pipeline, each
    only after a full track had been fetched and embedded:

        got 'null' for field 'signature'
            DocMetadata.defaultMetadata fills signature from
            instance.currentObject.componentId, which is None for a
            webhook-sourced object.

        got '{"dynamics.sharp...' for field 'facet_scores'
            Nested dicts are not a supported metadata type.

    So rather than special-casing fields, every value is normalised: nulls are
    dropped, mappings are JSON-encoded (preserving the audit trail as a string),
    and lists are flattened to lists of strings.
    """
    declared = set(getattr(type(metadata), 'model_fields', {}) or {})
    extras = dict(getattr(metadata, 'model_extra', None) or {})

    def drop(name):
        if name in declared:
            # Declared fields are typed str in the schema, so blank rather than
            # delete -- removing one would break model validation.
            setattr(metadata, name, '')
        else:
            try:
                delattr(metadata, name)
            except (AttributeError, ValueError):
                setattr(metadata, name, '')

    for name in list(declared) + list(extras):
        value = getattr(metadata, name, None)

        if value is None:
            drop(name)
        elif isinstance(value, (str, bool, int, float)):
            continue
        elif isinstance(value, dict):
            setattr(metadata, name, json.dumps(value, separators=(',', ':')))
        elif isinstance(value, (list, tuple, set)):
            cleaned = [str(item) for item in value if item is not None]
            if cleaned:
                setattr(metadata, name, cleaned)
            else:
                drop(name)
        else:
            setattr(metadata, name, str(value))


class IInstance(IInstanceBase):
    """Turns an audio stream into embedded, facet-labelled chunk documents.

    Two independent lane paths:

      audio -> documents   ingest. Buffer the stream, decode, slice into 10s
                           windows, embed each with CLAP's audio tower.
      questions -> questions  search. Embed the query with CLAP's TEXT tower.
                           Same vector space, so the query can be compared
                           directly against stored audio vectors.

    The audio arrives as an AVI stream (BEGIN/WRITE/END), not as a file path,
    so it is buffered to a scratch file first. ffmpeg needs to seek to read
    container metadata, which a pipe cannot do reliably for arbitrary formats,
    and the corpus is mixed-format LP rips. The file is deleted in every exit
    path -- audio is never retained.
    """

    IGlobal: IGlobal

    def open(self, obj: Entry):
        self._chunk_id = 0
        self._header: Dict[str, Any] = {}
        self._handle = None
        self._path = None
        self._pending: List[Doc] = []

    # ------------------------------------------------------------ audio lane

    def writeAudio(self, action: int, mimeType: str, buffer: bytes):
        if action == AVI_ACTION.BEGIN:
            # The BEGIN payload is a header, not media bytes.
            self._header = self._parse_header(buffer)
            self._open_scratch()
            return

        if action == AVI_ACTION.WRITE:
            if self._handle is not None and buffer:
                self._handle.write(buffer)
            return

        if action == AVI_ACTION.END:
            if self._handle is not None and buffer:
                self._handle.write(buffer)
            self._process_track()

    @staticmethod
    def _parse_header(buffer: bytes) -> Dict[str, Any]:
        """Read archive_audio's JSON header off the BEGIN payload.

        Returns {} for anything unrecognised rather than raising: another
        producer on the audio lane may send a bare BEGIN (audio_tts does) or
        arbitrary bytes, and a malformed header must not kill the stream.
        """
        if not buffer:
            return {}
        try:
            data = json.loads(bytes(buffer).decode('utf-8'))
        except (UnicodeDecodeError, ValueError):
            return {}
        if isinstance(data, dict) and data.get('header') == STREAM_HEADER:
            return data
        return {}

    def _open_scratch(self):
        scratch_dir = os.environ.get('ROCKETRIDE_INGEST_SCRATCH') or tempfile.gettempdir()
        os.makedirs(scratch_dir, exist_ok=True)
        handle = tempfile.NamedTemporaryFile(
            dir=scratch_dir, prefix='clap-', suffix='.audio', delete=False
        )
        self._handle = handle
        self._path = handle.name

    def _discard_scratch(self):
        """Close and delete the buffered audio. Called on success AND failure."""
        if self._handle is not None:
            try:
                self._handle.close()
            except Exception:
                pass
            self._handle = None
        if self._path and os.path.exists(self._path):
            try:
                os.remove(self._path)
            except OSError as exc:
                debug(f'    clap_embed: could not remove scratch {self._path}: {exc}')
        self._path = None

    def _process_track(self):
        """Decode the buffered track, embed every window, emit documents."""
        if not self._path:
            return
        if not self.instance.hasListener('documents'):
            self._discard_scratch()
            return

        try:
            self._handle.flush()
            self._handle.close()
            self._handle = None

            embedding = self.IGlobal.embedding
            samples = embedding.decode_to_pcm(self._path)
            chunks = embedding.chunk_waveform(samples)
            debug(f'    clap_embed: {len(chunks)} chunks from {samples.size / 48000:.1f}s of audio')

            for scored in embedding.embed_chunks(chunks):
                self._pending.append(self._build_doc(scored, embedding))
            # Single write per track — see FLUSH_EVERY note above.
            self._flush()
        finally:
            # Delete the audio whether or not embedding succeeded. This is the
            # stream-and-discard guarantee the storage budget depends on.
            self._discard_scratch()
            monitorStatus('')

    def _build_doc(self, scored: dict, embedding) -> Doc:
        metadata = DocMetadata.defaultMetadata(self)
        metadata.chunkId = self._chunk_id
        self._chunk_id += 1

        # Timestamps are the whole point: the result is a POSITION in a
        # recording, not the recording. DocMetadata allows extra fields.
        metadata.start_sec = scored['start']
        metadata.end_sec = scored['end']
        metadata.clap_model = embedding.model_name

        # Bibliographic provenance from the upstream header. These are the only
        # ground-truth facts the description LLM will see.
        for field in ('track_title', 'album_title', 'creators', 'year', 'source_item'):
            value = self._header.get(field)
            if value is not None:
                setattr(metadata, field, value)

        # Where to fetch the audio at playback time. Without it a hit can be
        # scored but never heard.
        source_url = self._resolve_source_url(metadata)
        if source_url:
            metadata.source_url = source_url
        else:
            debug('    clap_embed: no source URL on this stream; chunks will not be playable')

        for facet, value in scored['labels'].items():
            setattr(metadata, f'facet_{facet}', value)
        metadata.facet_scores = scored['scores']

        sanitise_metadata(metadata)

        return Doc(
            page_content=self._summarise(scored['labels']),
            embedding=scored['embedding'],
            embedding_model=embedding.model_name,
            metadata=metadata,
        )

    def _resolve_source_url(self, metadata) -> str | None:
        """Find the playback URL, trying each place it can legitimately appear."""
        candidates = [
            self._header.get('source_url'),  # archive_audio's BEGIN header
            getattr(metadata, 'parent', None),  # engine-set object path
        ]
        for value in candidates:
            if isinstance(value, str) and value.startswith(('http://', 'https://')):
                return value
        return None

    @staticmethod
    def _summarise(labels: dict) -> str:
        """Flatten facet labels into one readable line.

        This becomes the chunk's page_content. It is what a human sees when
        debugging a Pinecone hit, and what section_group aggregates into the
        prompt for the description LLM -- which never hears the audio.
        """
        parts = []
        for value in labels.values():
            if isinstance(value, list):
                parts.extend(value)
            elif value:
                parts.append(value)
        return '; '.join(parts)

    def _flush(self):
        if not self._pending:
            return
        self.instance.writeDocuments(self._pending)
        self._pending = []

    # -------------------------------------------------------- questions lane

    def writeQuestions(self, question):
        """Embed the search query with CLAP's text tower.

        The same node handles both directions on purpose: ingest and search MUST
        use one checkpoint, or the query vector and the stored audio vectors sit
        in unrelated spaces and every similarity score is meaningless.
        """
        if not question.questions:
            return
        embedding = self.IGlobal.embedding
        for q in question.questions:
            q.embedding = embedding.encode_query(q.text)
            q.embedding_model = embedding.model_name

    def close(self):
        self._flush()
        self._discard_scratch()
