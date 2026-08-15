# =============================================================================
# Process-level configuration for the section grouping node.
# =============================================================================

from rocketlib import IGlobalBase
from ai.common.config import Config


class IGlobal(IGlobalBase):
    """Holds the section boundary thresholds. Stateless otherwise."""

    similarity_threshold: float = 0.88
    min_section_seconds: float = 20.0
    max_section_seconds: float = 90.0
    max_labels: int = 3

    def beginGlobal(self):
        config = Config.getNodeConfig(self.glb.logicalType, self.glb.connConfig)
        self.similarity_threshold = float(config.get('similarity_threshold') or 0.88)
        # Never below 20s: the deliverable is a 20-second clip, so a shorter
        # section could not supply one.
        self.min_section_seconds = max(20.0, float(config.get('min_section_seconds') or 20.0))
        self.max_section_seconds = float(config.get('max_section_seconds') or 90.0)
        self.max_labels = int(config.get('max_labels') or 3)

    def endGlobal(self):
        pass
