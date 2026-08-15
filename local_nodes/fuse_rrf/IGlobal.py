# =============================================================================
# Process-level configuration for the two-layer fusion node.
# =============================================================================

from rocketlib import IGlobalBase
from ai.common.config import Config


class IGlobal(IGlobalBase):
    """Holds fusion constants. Stateless otherwise."""

    rrf_k: int = 60
    limit: int = 10
    clip_seconds: float = 20.0
    merge_gap_seconds: float = 2.0
    audio_model_hint: str = 'clap'

    def beginGlobal(self):
        config = Config.getNodeConfig(self.glb.logicalType, self.glb.connConfig)
        self.rrf_k = int(config.get('rrf_k') or 60)
        self.limit = int(config.get('limit') or 10)
        self.clip_seconds = float(config.get('clip_seconds') or 20.0)
        self.merge_gap_seconds = float(config.get('merge_gap_seconds') or 2.0)
        # Substring matched against each document's embedding_model to decide
        # which retrieval layer produced it.
        self.audio_model_hint = (config.get('audio_model_hint') or 'clap').lower()

    def endGlobal(self):
        pass
