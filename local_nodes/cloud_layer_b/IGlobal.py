# =============================================================================
# Process-level configuration for the Cloud-delegated retrieval layer.
# =============================================================================

import json
import os

from rocketlib import IGlobalBase, debug, warning
from ai.common.config import Config

from .cloud import DEFAULT_CLOUD_URI, CloudSession, resolve_variable, substitute_env, unresolved_names


class IGlobal(IGlobalBase):
    """Holds the Cloud connection shared by every object this node processes.

    The session is created lazily rather than in beginGlobal. Connecting takes
    about ten seconds, and doing it at pipeline load would make opening the
    canvas wait on a network round trip -- and would fail the whole pipeline if
    Cloud happened to be down, which is exactly the case this node is supposed
    to degrade through rather than crash on.
    """

    session: CloudSession = None
    required: bool = False
    top_k: int = 25

    def beginGlobal(self):
        config = Config.getNodeConfig(self.glb.logicalType, self.glb.connConfig)

        self._uri = (config.get('cloud_uri') or resolve_variable('ROCKETRIDE_CLOUD_URI') or DEFAULT_CLOUD_URI).strip()
        self._apikey = (config.get('apikey') or resolve_variable('ROCKETRIDE_APIKEY') or '').strip()
        self._trace = config.get('trace') or 'none'
        self.required = bool(config.get('required', False))
        self.top_k = int(config.get('top_k', 25) or 25)

        self._spec = self._load_spec(config.get('pipeline_path'), config)

    def _load_spec(self, pipeline_path, config):
        if not pipeline_path:
            warning('cloud_layer_b: no pipeline_path configured; the Cloud layer is disabled')
            return None
        if not os.path.exists(pipeline_path):
            warning(f'cloud_layer_b: no pipeline at {pipeline_path}; the Cloud layer is disabled')
            return None
        with open(pipeline_path, 'r', encoding='utf-8') as handle:
            spec = json.load(handle)

        # Bake the credentials in: the Cloud engine cannot read our .env. Any
        # credential also handed to this node directly takes priority over what
        # the task environment offers.
        extra = {
            name: config[key]
            for key, name in (
                ('openai_key', 'ROCKETRIDE_OPENAI_KEY'),
                ('pinecone_key', 'ROCKETRIDE_PINECONE_KEY'),
                ('index_text', 'ROCKETRIDE_PINECONE_INDEX_TEXT'),
            )
            if config.get(key)
        }
        resolved = substitute_env(spec, extra)

        missing = unresolved_names(resolved)
        if missing:
            # Left unresolved these travel to Cloud as literal '${...}' strings
            # and come back as an authentication failure, which points at the
            # wrong problem entirely. Refuse instead.
            warning(
                'cloud_layer_b: could not resolve '
                + ', '.join(sorted(missing))
                + ' for the Cloud pipeline; the Cloud layer is disabled'
            )
            return None
        return resolved

    def get_session(self):
        """Return a connected session, or None if the layer cannot be used."""
        if self._spec is None:
            return None
        if not self._apikey:
            warning('cloud_layer_b: ROCKETRIDE_APIKEY is not set; the Cloud layer is disabled')
            return None
        if self.session is None:
            self.session = CloudSession(self._uri, self._apikey, self._spec, trace=self._trace)
            self.session.connect()
            debug(f'    cloud_layer_b: connected to {self._uri}')
        return self.session

    def endGlobal(self):
        if self.session is not None:
            self.session.close()
            self.session = None
