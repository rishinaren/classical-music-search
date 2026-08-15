# =============================================================================
# Per-object lane handling for the Cloud-delegated retrieval layer.
# =============================================================================

from typing import Dict, List

from rocketlib import Entry, IInstanceBase, debug, warning
from ai.common.schema import Doc

from .IGlobal import IGlobal


class IInstance(IInstanceBase):
    """Runs Layer B of the hybrid search on RocketRide Cloud.

    questions -> documents, questions

    Layer B is description similarity: embed the query with
    text-embedding-3-small, search the section-description index, return the
    matching sections. Every step of that is a stock RocketRide component, so
    unlike Layer A it does not have to run here -- and this node moves it to
    Cloud, where the pipeline `pipelines/cloud_layer_b.pipe` is the thing
    actually doing the work.

    Why this split and not another: Cloud has no mechanism for installing
    custom nodes, so anything touching CLAP (a 2 GB checkpoint pinned to this
    machine's GPU) or the RRF fusion has to stay local. Layer B touches
    neither. Pinecone is a hosted service, so the Cloud engine reads exactly
    the vectors the local ingest wrote -- the split costs nothing in data
    movement and needs no re-ingest.

    Failure is soft by default. If Cloud is unreachable the node emits no
    documents and the search degrades to Layer A alone, which is a worse result
    rather than no result. Set `required` to make it hard-fail instead.
    """

    IGlobal: IGlobal

    def open(self, obj: Entry):
        pass

    def writeQuestions(self, question):
        """Ask Cloud and emit its hits; the question forwards by default.

        Order matters and falls out of that default: fuse_rrf collects
        documents silently and treats the arriving question as the signal to
        fuse, so the documents must be on the lane first. Returning normally
        rather than forwarding the question by hand keeps them in that order,
        and it means a Cloud outage still lets the question through -- fusion
        then runs on the audio layer alone instead of stalling.
        """
        for q in getattr(question, 'questions', None) or []:
            text = (q.text or '').strip()
            if not text:
                continue
            documents = self._search(text)
            if documents:
                self.instance.writeDocuments(documents)

    def _search(self, text: str) -> List[Doc]:
        session = self.IGlobal.get_session()
        if session is None:
            if self.IGlobal.required:
                raise RuntimeError('cloud_layer_b is required but no Cloud session is available')
            return []

        try:
            payloads = session.ask(text)
        except Exception as exc:
            if self.IGlobal.required:
                raise
            warning(f'cloud_layer_b: Cloud search failed, continuing with Layer A only: {exc}')
            return []

        documents = [doc for doc in (self._to_doc(p) for p in payloads[: self.IGlobal.top_k]) if doc is not None]
        debug(f'    cloud_layer_b: {len(documents)} section(s) from Cloud for "{text[:60]}"')
        return documents

    @staticmethod
    def _to_doc(payload: Dict):
        """Rebuild a Doc from the JSON Cloud returned.

        Pinecone stores every metadata value as a string, so `is_section`
        arrives as the string 'True' and `start_sec` as '85'. fuse_rrf reads
        both -- `is_section` to tell the layers apart and the times to cluster
        overlapping hits -- and a string there would make the truthiness test
        pass for 'False' and the float() conversion throw. Coerce them back.
        """
        try:
            doc = Doc.model_validate(payload)
        except Exception:
            return None

        metadata = doc.metadata
        if metadata is None:
            return doc

        value = getattr(metadata, 'is_section', None)
        if isinstance(value, str):
            metadata.is_section = value.strip().lower() in ('true', '1', 'yes')

        for name in ('start_sec', 'end_sec', 'chunk_count'):
            value = getattr(metadata, name, None)
            if isinstance(value, str):
                try:
                    setattr(metadata, name, float(value))
                except ValueError:
                    pass

        if doc.score is not None and isinstance(doc.score, str):
            try:
                doc.score = float(doc.score)
            except ValueError:
                doc.score = 0.0
        return doc

    def close(self):
        pass
