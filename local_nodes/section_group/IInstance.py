# =============================================================================
# Per-object lane handling for the section grouping node.
# =============================================================================

import json
from typing import Any, Dict, List

from rocketlib import Entry, IInstanceBase, debug
from ai.common.schema import Doc, DocMetadata

from .IGlobal import IGlobal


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
    """Merges consecutive similar chunks into musical sections.

    documents -> documents. Input is 10-second CLAP chunks; output is one
    document per section, carrying no embedding, for the description LLM and
    then a text embedder downstream.

    Why sections rather than chunks or whole pieces:

      Describing a whole piece gives one blurred sentence for forty minutes of
      music that may move from a solo cello to a full orchestra. Describing
      every 10s chunk is the opposite failure -- ~31,000 LLM calls for this
      corpus, and adjacent overlapping chunks produce near-identical prose that
      pollutes the text index with duplicates.

      A section is the natural unit: contiguous audio that stays musically the
      same. A boundary is where the sound genuinely changes.

    Boundaries are detected two ways, because they catch different things:
      - cosine distance between consecutive CLAP vectors, which catches gradual
        drift a label comparison would miss;
      - a change in the dominant instrumentation label, which catches an abrupt
        entry the cosine threshold might smooth over.
    """

    IGlobal: IGlobal

    def open(self, obj: Entry):
        self._chunks: List[Doc] = []
        self._emitted = 0
        # chunkId must stay unique per source object: Pinecone dedupes on
        # (objectId, chunkId), so a counter that restarts would silently
        # overwrite earlier sections of the same recording.
        self._section_counter = 0

    def writeDocuments(self, documents: List[Doc]):
        self._chunks.extend(documents)
        # Sections can only be cut once the whole track has arrived, so nothing
        # goes downstream yet.
        return self.preventDefault()

    def close(self):
        self._flush()

    # ------------------------------------------------------------- grouping

    def _flush(self):
        if not self._chunks:
            return

        # Chunks from different recordings must never share a section, even if
        # they happen to sound alike. Grouping key first, order second.
        by_source: Dict[str, List[Doc]] = {}
        for doc in self._chunks:
            key = str(self._meta(doc, 'source_url') or self._meta(doc, 'parent') or '')
            by_source.setdefault(key, []).append(doc)

        sections: List[Doc] = []
        for key, docs in by_source.items():
            docs.sort(key=lambda d: (self._meta(d, 'start_sec') or 0.0))
            for group in self._split(docs):
                sections.append(self._build_section(group))

        debug(f'    section_group: {len(self._chunks)} chunks -> {len(sections)} sections')
        if sections:
            self.instance.writeDocuments(sections)
            self._emitted += len(sections)
        self._chunks = []

    def _split(self, docs: List[Doc]) -> List[List[Doc]]:
        """Cut an ordered chunk list into contiguous runs."""
        min_seconds = self.IGlobal.min_section_seconds
        max_seconds = self.IGlobal.max_section_seconds
        threshold = self.IGlobal.similarity_threshold

        groups: List[List[Doc]] = []
        current: List[Doc] = []

        for doc in docs:
            if not current:
                current = [doc]
                continue

            span = (self._meta(doc, 'end_sec') or 0.0) - (self._meta(current[0], 'start_sec') or 0.0)

            # A section that has run long is cut regardless of similarity: a
            # ten-minute unchanging passage still needs more than one 20s
            # candidate window to be retrievable.
            if span >= max_seconds:
                groups.append(current)
                current = [doc]
                continue

            similar = self._similarity(current[-1], doc) >= threshold
            same_instrument = self._dominant(current[-1]) == self._dominant(doc)

            if similar and same_instrument:
                current.append(doc)
                continue

            # Below the minimum a boundary is ignored: brief flickers (a single
            # loud chord, one bar of silence) are not section changes, and
            # honouring them would produce sections too short to describe.
            if span < min_seconds:
                current.append(doc)
            else:
                groups.append(current)
                current = [doc]

        if current:
            groups.append(current)
        return groups

    def _similarity(self, left: Doc, right: Doc) -> float:
        """Cosine between two chunk vectors. CLAP output is already L2-normalised."""
        a, b = left.embedding, right.embedding
        if not a or not b or len(a) != len(b):
            return 0.0
        return float(sum(x * y for x, y in zip(a, b)))

    @staticmethod
    def _dominant(doc: Doc):
        """Top instrumentation label, which is the most reliable facet."""
        value = getattr(doc.metadata, 'facet_instrumentation', None)
        if isinstance(value, list):
            return value[0] if value else None
        return value

    # -------------------------------------------------------------- building

    def _build_section(self, group: List[Doc]) -> Doc:
        first, last = group[0], group[-1]
        start = self._meta(first, 'start_sec') or 0.0
        end = self._meta(last, 'end_sec') or 0.0

        metadata = DocMetadata.defaultMetadata(self)
        metadata.chunkId = self._next_chunk_id()
        metadata.start_sec = start
        metadata.end_sec = end
        metadata.chunk_count = len(group)
        metadata.is_section = True

        # Carry provenance forward so a retrieved section is traceable and,
        # crucially, playable.
        for field in ('source_url', 'track_title', 'album_title', 'creators', 'year', 'source_item', 'clap_model'):
            value = self._meta(first, field)
            if value is not None:
                setattr(metadata, field, value)

        tallies = self._tally(group)
        for facet, labels in tallies.items():
            setattr(metadata, f'facet_{facet}', labels)

        # The embedding field is OMITTED, not set to None: Doc.embedding is
        # annotated List[float], so an explicit None fails pydantic validation
        # while leaving it unset is fine. A text embedder downstream fills it in
        # for index B — carrying the 512-d CLAP vector here would collide with
        # that index's dimension.
        sanitise_metadata(metadata)

        return Doc(
            page_content=self._describe(metadata, tallies, start, end),
            metadata=metadata,
        )

    def _next_chunk_id(self) -> int:
        value = getattr(self, '_section_counter', 0)
        self._section_counter = value + 1
        return value

    def _tally(self, group: List[Doc]) -> Dict[str, List[str]]:
        """Rank each facet's labels by how much of the section they cover."""
        counts: Dict[str, Dict[str, int]] = {}
        for doc in group:
            # DocMetadata is a pydantic model with extra='allow', so the facet_*
            # fields live in model_extra and are NOT listed by dir(). Iterating
            # dir() silently finds nothing and every section comes out unlabelled.
            for attr in self._extra_fields(doc.metadata):
                if not attr.startswith('facet_') or attr == 'facet_scores':
                    continue
                facet = attr[len('facet_') :]
                value = getattr(doc.metadata, attr)
                labels = value if isinstance(value, list) else [value]
                for label in labels:
                    if label:
                        counts.setdefault(facet, {}).setdefault(label, 0)
                        counts[facet][label] += 1

        ranked: Dict[str, List[str]] = {}
        for facet, tally in counts.items():
            ordered = sorted(tally.items(), key=lambda kv: -kv[1])
            # Keep labels present in at least a third of the section, so a
            # one-chunk artefact does not end up describing the whole passage.
            floor = max(1, len(group) // 3)
            kept = [label for label, n in ordered if n >= floor] or [ordered[0][0]]
            ranked[facet] = kept[: self.IGlobal.max_labels]
        return ranked

    @staticmethod
    def _describe(metadata, tallies: Dict[str, List[str]], start: float, end: float) -> str:
        """Compose the section's page_content.

        This text is the ENTIRE input to the description LLM, which never hears
        the audio. Bibliographic facts come first because they are ground truth
        from the archive; the facet labels are model inference and are marked as
        such so the LLM does not present them with the same confidence.
        """
        lines = []
        title = getattr(metadata, 'track_title', None) or getattr(metadata, 'album_title', None)
        if title:
            lines.append(f'Recording: {title}')
        creators = getattr(metadata, 'creators', None)
        if creators:
            lines.append(f'Performers/composer: {", ".join(creators) if isinstance(creators, list) else creators}')
        year = getattr(metadata, 'year', None)
        if year:
            lines.append(f'Recorded: {year}')
        lines.append(f'Section: {start:.0f}s to {end:.0f}s ({end - start:.0f}s long)')

        for facet, labels in sorted(tallies.items()):
            lines.append(f'{facet.replace("_", " ")}: {", ".join(labels)}')
        return '\n'.join(lines)

    @staticmethod
    def _extra_fields(metadata) -> List[str]:
        """Names of the dynamically-attached metadata fields.

        Everything clap_embed stamps on (start_sec, facet_*, source_url) is an
        'extra' field on the pydantic model, reachable by getattr but absent
        from dir(). model_extra is the supported way to enumerate them; the
        model_dump fallback covers older pydantic.
        """
        extra = getattr(metadata, 'model_extra', None)
        if extra:
            return list(extra)
        dump = getattr(metadata, 'model_dump', None)
        return list(dump()) if callable(dump) else []

    @staticmethod
    def _meta(doc: Doc, field: str) -> Any:
        return getattr(doc.metadata, field, None) if doc.metadata is not None else None
