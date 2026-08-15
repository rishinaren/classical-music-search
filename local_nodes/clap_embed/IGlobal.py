# =============================================================================
# Process-level lifecycle for the CLAP embedding node.
# =============================================================================

from rocketlib import IGlobalBase
from ai.common.config import Config


class IGlobal(IGlobalBase):
    """Owns the single CLAP model instance for this process.

    The checkpoint is ~2 GB and the facet vocabulary costs 110 text-tower
    forward passes to embed. Both happen once here, in beginGlobal, rather than
    per track or per chunk.
    """

    embedding = None

    def beginGlobal(self):
        from .clap import ClapEmbedding

        config = Config.getNodeConfig(self.glb.logicalType, self.glb.connConfig)
        self.embedding = ClapEmbedding(config)

    def endGlobal(self):
        # Drop the reference so torch can release the model (and, on MPS, its
        # GPU allocations) when the pipeline finishes.
        self.embedding = None
