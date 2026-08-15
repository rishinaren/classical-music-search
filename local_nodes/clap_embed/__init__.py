from .IGlobal import IGlobal
from .IInstance import IInstance


def getEmbedding():
    """Expose the embedding class for direct use, matching embedding_* nodes."""
    from .clap import ClapEmbedding

    return ClapEmbedding


__all__ = [
    'IGlobal',
    'IInstance',
    'getEmbedding',
]
