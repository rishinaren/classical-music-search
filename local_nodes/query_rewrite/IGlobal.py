# =============================================================================
# Process-level configuration for the query rewriting node.
# =============================================================================

import json
import os

from rocketlib import IGlobalBase, debug
from ai.common.config import Config

# Facets worth steering the rewrite toward. Era and dynamics are omitted on
# purpose: era is a recording-character signal rather than something a listener
# asks for, and dynamics wording ('loud', 'quiet') tends to crowd out the more
# discriminative instrumentation terms in a one-sentence rewrite.
HINT_FACETS = ('instrumentation', 'texture', 'tempo_rhythm', 'mood')

# Cap per facet so the prompt stays small; the full 110 terms would dominate
# the context and push the model toward listing vocabulary rather than writing
# a sentence.
MAX_TERMS_PER_FACET = 14


class IGlobal(IGlobalBase):
    """Builds the controlled-vocabulary hint injected into every rewrite."""

    vocabulary_hint: str = ''

    def beginGlobal(self):
        config = Config.getNodeConfig(self.glb.logicalType, self.glb.connConfig)
        self.vocabulary_hint = self._build_hint(config.get('vocab_path'))

    def _build_hint(self, vocab_path: str | None) -> str:
        if not vocab_path:
            vocab_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'facets.json')
        if not os.path.exists(vocab_path):
            # The node still works without the hint; the rewrite is just less
            # aligned with the vocabulary the corpus was labelled against.
            debug(f'    query_rewrite: no vocabulary at {vocab_path}; rewriting without a hint')
            return '(no controlled vocabulary available)'

        with open(vocab_path, 'r', encoding='utf-8') as handle:
            vocab = json.load(handle)

        parts = []
        for facet_name in HINT_FACETS:
            facet = vocab['facets'].get(facet_name)
            if not facet:
                continue
            labels = [term['label'] for term in facet['terms'][:MAX_TERMS_PER_FACET]]
            parts.append(f'{facet_name.replace("_", " ")}: {", ".join(labels)}')
        return ' | '.join(parts)

    def endGlobal(self):
        pass
