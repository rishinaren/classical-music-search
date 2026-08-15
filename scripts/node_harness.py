"""Run local nodes outside the engine.

The nodes import `rocketlib`, `depends` and `ai.common.*`, which exist only
inside a running RocketRide engine. Rather than weaken the nodes with import
guards -- they should match the built-in nodes exactly so they stay
upstreamable -- this harness installs stand-ins into sys.modules first.

`Doc` and `DocMetadata` are the real classes from the engine repo's Python
client wherever it can be found, so field behaviour (notably
DocMetadata's extra='allow', which every custom metadata field depends on) is
genuine rather than approximated. A minimal local stand-in is used only if the
repo is not present.
"""

import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLIENT_SRC = ROOT.parent / 'rocketride-server' / 'packages' / 'client-python' / 'src'


def _install_schema():
    """Prefer the engine repo's real Doc/DocMetadata; fall back to a stand-in."""
    if CLIENT_SRC.exists():
        sys.path.insert(0, str(CLIENT_SRC))
        try:
            from rocketride.schema.doc import Doc
            from rocketride.schema.doc_metadata import DocMetadata

            return Doc, DocMetadata, 'engine repo'
        except Exception:
            pass

    from pydantic import BaseModel, ConfigDict

    class DocMetadata(BaseModel):
        model_config = ConfigDict(extra='allow')
        objectId: str = 'test'
        chunkId: int = 0
        nodeId: str = 'test-node'
        parent: str = ''
        permissionId: int = 0
        isDeleted: bool = False
        isTable: bool = False
        tableId: int = 0
        signature: str = ''

        @staticmethod
        def defaultMetadata(pInstance=None, **overrides):
            return DocMetadata(**overrides)

    class Doc(BaseModel):
        model_config = ConfigDict(extra='allow')
        type: str = 'Document'
        page_content: str | None = None
        embedding_model: str | None = None
        embedding: list | None = None
        score: float | None = None
        metadata: DocMetadata | None = None

    return Doc, DocMetadata, 'local stand-in'


Doc, DocMetadata, _SCHEMA_SOURCE = _install_schema()

if not hasattr(DocMetadata, 'defaultMetadata'):  # older client revisions
    DocMetadata.defaultMetadata = staticmethod(lambda pInstance=None, **kw: DocMetadata(**kw))


def install_stubs():
    """Provide the engine-only modules the nodes import at module scope."""
    depends = types.ModuleType('depends')
    depends.depends = lambda *a, **k: None
    sys.modules['depends'] = depends

    class AVI_ACTION:
        BEGIN, WRITE, END = 0, 1, 2

    rocketlib = types.ModuleType('rocketlib')
    rocketlib.debug = lambda *a: None
    rocketlib.warning = lambda *a: print('   [warn]', *a)
    rocketlib.monitorStatus = lambda *a: None
    rocketlib.AVI_ACTION = AVI_ACTION
    rocketlib.Entry = object
    rocketlib.IInstanceBase = type('IInstanceBase', (), {})
    rocketlib.IGlobalBase = type('IGlobalBase', (), {})
    sys.modules['rocketlib'] = rocketlib

    rocketlib_types = types.ModuleType('rocketlib.types')
    rocketlib_types.IInvokeLLM = type('IInvokeLLM', (), {})
    sys.modules['rocketlib.types'] = rocketlib_types

    ai = types.ModuleType('ai')
    ai_common = types.ModuleType('ai.common')
    ai_schema = types.ModuleType('ai.common.schema')
    ai_schema.Doc = Doc
    ai_schema.DocMetadata = DocMetadata
    ai_schema.Question = type('Question', (), {})
    ai_schema.QuestionType = type('QuestionType', (), {'QUESTION': 'question'})
    ai_config = types.ModuleType('ai.common.config')

    class Config:
        @staticmethod
        def getNodeConfig(_type, conn):
            return conn or {}

    ai_config.Config = Config
    ai_avi = types.ModuleType('ai.common.avi')
    ai_desc = types.ModuleType('ai.common.avi.descriptor')
    ai_desc.descriptor_from_payload = lambda b: None
    ai_desc.descriptor_to_payload = lambda d: b''
    ai_desc.build_stream_descriptor = lambda *a, **k: None
    ai_desc.attach_source = lambda md, desc: None
    ai_desc.attach_name = lambda *a, **k: None

    for name, module in [
        ('ai', ai), ('ai.common', ai_common), ('ai.common.schema', ai_schema),
        ('ai.common.config', ai_config), ('ai.common.avi', ai_avi),
        ('ai.common.avi.descriptor', ai_desc),
    ]:
        sys.modules[name] = module


class Sink:
    """Captures whatever a node writes downstream.

    Also stands in for the engine-provided `instance` surface. DocMetadata's
    constructor reads instance.currentObject to auto-fill the source backlink,
    so those attributes have to be present or every node that builds metadata
    raises.
    """

    def __init__(self):
        self.documents = []
        self.audio = []
        self.currentObject = types.SimpleNamespace(
            objectId='test-object',
            path='https://a/1.mp3',
            permissionId=0,
            componentId='test-component',
        )

    def writeDocuments(self, docs):
        self.documents.extend(docs)

    def writeAudio(self, action, mime, buffer=b''):
        self.audio.append((action, mime, len(buffer or b'')))

    def hasListener(self, _lane):
        return True


def load_node_instance(node_name: str, config: dict):
    """Import a local node and return (instance, sink) ready to drive."""
    install_stubs()
    sys.path.insert(0, str(ROOT))

    import importlib

    module = importlib.import_module(f'local_nodes.{node_name}')

    glb = module.IGlobal()
    glb.glb = types.SimpleNamespace(logicalType=node_name, connConfig=config)
    glb.beginGlobal()

    instance = module.IInstance()
    instance.IGlobal = glb
    sink = Sink()
    instance.instance = sink
    # DocMetadata also reads IEndpoint.endpoint.jobConfig['nodeId'].
    instance.IEndpoint = types.SimpleNamespace(
        endpoint=types.SimpleNamespace(jobConfig={'nodeId': 'test-node'}, bag={})
    )
    instance.preventDefault = lambda: None
    return instance, sink


def make_chunk(start: float, label: str, base: list, length: float = 10.0):
    """A synthetic clap_embed output chunk."""
    md = DocMetadata.defaultMetadata(None, objectId='obj', chunkId=int(start))
    md.start_sec = start
    md.end_sec = start + length
    md.source_url = 'https://a/1.mp3'
    md.track_title = 'Test Recording'
    md.creators = ['Test Composer']
    md.facet_instrumentation = [label]
    md.facet_tempo_rhythm = 'moderate'
    md.facet_scores = {}
    # Unit vector so cosine between same-label chunks is 1.0 and between
    # different-label chunks is 0.0 — well either side of the 0.88 threshold.
    return Doc(page_content=label, embedding=list(base), embedding_model='clap-test', metadata=md)


def make_hit(url: str, start: float, end: float, score: float, model: str, section: bool = False):
    """A synthetic Pinecone search hit."""
    md = DocMetadata.defaultMetadata(None, objectId=url, chunkId=int(start))
    md.start_sec = start
    md.end_sec = end
    md.source_url = url
    md.is_section = section
    return Doc(page_content='hit', embedding_model=model, score=score, metadata=md)
