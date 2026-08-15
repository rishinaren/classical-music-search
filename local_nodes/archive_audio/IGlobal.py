# =============================================================================
# Process-level configuration for the streaming audio fetch node.
# =============================================================================

from rocketlib import IGlobalBase
from ai.common.config import Config


class IGlobal(IGlobalBase):
    """Holds fetch settings. No model or connection to keep alive."""

    timeout: int = 180
    retries: int = 3
    user_agent: str = 'classical-search/1.0'

    def beginGlobal(self):
        config = Config.getNodeConfig(self.glb.logicalType, self.glb.connConfig)
        self.timeout = int(config.get('timeout') or 180)
        self.retries = int(config.get('retries') or 3)
        # A descriptive User-Agent is a courtesy to the archive we are streaming
        # from, and makes our traffic identifiable if it ever needs throttling.
        self.user_agent = config.get('user_agent') or 'classical-search/1.0'

    def endGlobal(self):
        pass
