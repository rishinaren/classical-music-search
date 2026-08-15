# =============================================================================
# Process-level configuration for the section description node.
# =============================================================================

from rocketlib import IGlobalBase
from ai.common.config import Config


class IGlobal(IGlobalBase):
    """Holds description settings. The LLM arrives over the control plane."""

    max_words: int = 45
    batch_size: int = 1

    def beginGlobal(self):
        config = Config.getNodeConfig(self.glb.logicalType, self.glb.connConfig)
        self.max_words = int(config.get('max_words') or 45)
        self.batch_size = max(1, int(config.get('batch_size') or 1))

    def endGlobal(self):
        pass
