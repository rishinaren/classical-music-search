# =============================================================================
# Per-object lane handling for the two-layer fusion node.
# =============================================================================

from typing import Dict, List, Tuple

from rocketlib import Entry, IInstanceBase, debug
from ai.common.schema import Doc

from .IGlobal import IGlobal


class IInstance(IInstanceBase):
    """Fuses the audio and description retrieval layers, then cuts the clip.

    documents  -> collected silently from BOTH Pinecone stores
    questions  -> triggers fusion and emits the ranked result

    Two jobs:

    1. Reciprocal Rank Fusion. The two layers produce scores that are not
       comparable -- Layer A is cosine between a CLAP text vector and a CLAP
       audio vector, Layer B is cosine between two OpenAI text vectors. Their
       absolute values live on different scales, so averaging or thresholding
       them is meaningless. RRF discards the magnitudes and combines RANKS:

           score(d) = sum over layers of 1 / (k + rank(d))

       A document near the top of either list scores well; one near the top of
       both wins. k damps the advantage of a single first place.

    2. Cutting the 20-second clip. Layer A hits are 10s chunks and Layer B hits
       are 20-90s sections, but the deliverable is always exactly 20 seconds.
       Adjacent chunk hits from the same recording are merged first -- chunks
       overlap by 50%, so a strong passage usually surfaces as two or three
       neighbours, and returning them separately would show the user the same
       moment three times.
    """

    IGlobal: IGlobal

    def open(self, obj: Entry):
        self._layers: Dict[str, List[Doc]] = {}

    # ------------------------------------------------------------- collecting

    def writeDocuments(self, documents: List[Doc]):
        """Bucket incoming documents by which layer produced them.

        The two stores are told apart by embedding_model rather than by the
        component they arrived from: the lane carries no sender identity, but a
        document from the CLAP index necessarily carries the CLAP model name and
        one from the text index carries the text model's.
        """
        for doc in documents:
            self._layers.setdefault(self._layer_of(doc), []).append(doc)
        # Nothing is emitted until the question arrives to trigger fusion.
        return self.preventDefault()

    def _layer_of(self, doc: Doc) -> str:
        """Decide which retrieval layer produced a hit.

        `is_section` is the primary signal, not embedding_model: only
        section_group sets it, so it cleanly separates index B (sections) from
        index A (raw chunks). embedding_model looked like the natural
        discriminator but Pinecone does not return it on search hits, so every
        result fell into 'unknown' and RRF silently degenerated into a single
        ranked list -- fusion that never fused.
        """
        metadata = doc.metadata
        if metadata is not None and getattr(metadata, 'is_section', False):
            return 'text'

        model = (doc.embedding_model or '').lower()
        if model:
            return 'audio' if self.IGlobal.audio_model_hint in model else 'text'

        # A chunk-shaped hit with no section marker came from the audio index.
        return 'audio'

    # -------------------------------------------------------------- fusing

    def writeQuestions(self, question):
        fused = self._fuse()
        if fused:
            self.instance.writeDocuments(fused)
        self._layers = {}

    def _fuse(self) -> List[Doc]:
        if not self._layers:
            return []

        # 1. Rank within each layer. Pinecone returns scored hits but not
        #    necessarily sorted, and RRF depends only on the ordering.
        ranked: List[Tuple[str, int, Doc]] = []
        for layer, docs in self._layers.items():
            for rank, doc in enumerate(sorted(docs, key=lambda d: -(d.score or 0.0)), start=1):
                ranked.append((layer, rank, doc))

        # 2. Cluster hits that refer to the same moment, ACROSS layers. Chunks
        #    overlap by 50% and sections span many chunks, so one passage
        #    legitimately arrives as several hits with different boundaries.
        clusters = self._cluster(ranked)

        # 3. Score each cluster. Critically, a layer contributes only its BEST
        #    rank for the passage -- summing every overlapping chunk would let a
        #    single passage found three times by ONE layer outscore a passage
        #    both layers agree on, which inverts the point of fusing.
        k = self.IGlobal.rrf_k
        scored: List[Tuple[float, Doc, List[str]]] = []
        for cluster in clusters:
            best_rank: Dict[str, int] = {}
            for layer, rank, _doc in cluster:
                if layer not in best_rank or rank < best_rank[layer]:
                    best_rank[layer] = rank
            score = sum(1.0 / (k + rank) for rank in best_rank.values())
            representative = self._representative([doc for _l, _r, doc in cluster])
            scored.append((score, representative, sorted(best_rank)))

        scored.sort(key=lambda t: -t[0])
        results = [self._to_clip(doc, score, layers) for score, doc, layers in scored[: self.IGlobal.limit]]
        debug(
            f'    fuse_rrf: {len(ranked)} hits across {len(self._layers)} layer(s) '
            f'-> {len(clusters)} passages -> {len(results)} clips'
        )
        return results

    def _cluster(self, ranked: List[Tuple[str, int, Doc]]) -> List[List[Tuple[str, int, Doc]]]:
        """Group hits that overlap in time within the same recording."""
        gap = self.IGlobal.merge_gap_seconds
        clusters: List[List[Tuple[str, int, Doc]]] = []
        bounds: List[Tuple[str, float, float]] = []

        # Longest hits first so a section anchors the cluster that the chunks
        # inside it then join, rather than each chunk starting its own.
        for entry in sorted(ranked, key=lambda t: -(self._span(t[2]))):
            source, start, end = self._extent(entry[2])
            placed = False
            for index, (c_source, c_start, c_end) in enumerate(bounds):
                if c_source != source:
                    continue
                if start < c_end + gap and end > c_start - gap:
                    clusters[index].append(entry)
                    bounds[index] = (c_source, min(c_start, start), max(c_end, end))
                    placed = True
                    break
            if not placed:
                clusters.append([entry])
                bounds.append((source, start, end))
        return clusters

    @staticmethod
    def _representative(docs: List[Doc]) -> Doc:
        """Pick which document represents the passage in the result.

        Sections win over chunks because only a section carries the written
        description a user actually reads; among equals, the better score wins.
        """
        def key(doc: Doc):
            return (bool(getattr(doc.metadata, 'is_section', False)), doc.score or 0.0)

        return max(docs, key=key)

    @staticmethod
    def _extent(doc: Doc) -> Tuple[str, float, float]:
        source = getattr(doc.metadata, 'source_url', None) or getattr(doc.metadata, 'parent', '') or ''
        start = float(getattr(doc.metadata, 'start_sec', 0.0) or 0.0)
        end = float(getattr(doc.metadata, 'end_sec', start) or start)
        return source, start, end

    def _span(self, doc: Doc) -> float:
        _source, start, end = self._extent(doc)
        return end - start

    def _to_clip(self, doc: Doc, score: float, layers: List[str]) -> Doc:
        """Stamp the exact 20-second window onto the result."""
        clip = self.IGlobal.clip_seconds
        start = float(getattr(doc.metadata, 'start_sec', 0.0) or 0.0)
        end = float(getattr(doc.metadata, 'end_sec', start + clip) or start + clip)

        span = end - start
        if span > clip:
            # A section is longer than the clip: take the middle, which is the
            # part most likely to be characteristic rather than transitional.
            offset = (span - clip) / 2.0
            clip_start = start + offset
        else:
            # A chunk is shorter: extend around its centre, without running
            # before the start of the recording.
            clip_start = max(0.0, start - (clip - span) / 2.0)

        doc.score = score
        doc.metadata.clip_start_sec = round(clip_start, 2)
        doc.metadata.clip_end_sec = round(clip_start + clip, 2)
        doc.metadata.matched_layers = layers
        doc.metadata.fusion_score = round(score, 6)

        # A byte-range playback URL is not possible for a compressed stream, but
        # archive.org serves range requests, so a player can seek to this offset.
        source_url = getattr(doc.metadata, 'source_url', None)
        if source_url:
            doc.metadata.play_url = f'{source_url}#t={clip_start:.1f},{clip_start + clip:.1f}'
        return doc

    def close(self):
        pass
