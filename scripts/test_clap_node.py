#!/usr/bin/env python3
"""Exercise local_nodes/clap_embed/clap.py outside the engine.

clap.py imports `depends` and `rocketlib`, which only exist inside a running
RocketRide engine. Rather than weaken the node with import guards -- it should
match the conventions of the built-in nodes exactly -- this harness injects
stub modules into sys.modules before importing it.

That lets the real scoring path (decode -> chunk -> embed -> calibrate ->
per-facet softmax) be tested on real audio without standing up the engine.

Run:  .venv/bin/python scripts/test_clap_node.py
"""

import json
import sys
import tempfile
import types
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def install_engine_stubs():
    """Provide the engine-only modules clap.py imports at module scope."""
    depends = types.ModuleType('depends')
    depends.depends = lambda *_a, **_k: None  # deps already in the venv
    sys.modules['depends'] = depends

    rocketlib = types.ModuleType('rocketlib')
    rocketlib.debug = lambda *a: print('   [debug]', *a)
    rocketlib.monitorStatus = lambda *a: None
    sys.modules['rocketlib'] = rocketlib


def main():
    install_engine_stubs()
    sys.path.insert(0, str(ROOT / 'local_nodes' / 'clap_embed'))
    from clap import ClapEmbedding  # noqa: E402  (deliberately after stubs)

    print('constructing ClapEmbedding ...')
    clap = ClapEmbedding(
        {
            'model': 'laion/larger_clap_music_and_speech',
            'device': 'auto',
            'cache_dir': str(ROOT / '.models'),
            'vocab_path': str(ROOT / 'vocab' / 'facets.json'),
            'calibration_path': str(ROOT / 'vocab' / 'calibration.json'),
            'chunk_seconds': 10,
            'hop_seconds': 5,
        }
    )
    print(f'\n  vector_size={clap.vector_size}  model={clap.model_name}\n')

    seed = json.loads((ROOT / 'corpus' / 'seed.json').read_text())
    target = next(
        (t for t in seed['tracks'] if 'Motet VI' in t['track_title']),
        seed['tracks'][0],
    )
    print(f'track: {target["track_title"]}')
    print(f'       {", ".join(target["creators"])[:70]}')
    print(f'       {target["duration_sec"] / 60:.1f} min\n')

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'track.mp3'
        req = urllib.request.Request(target['url'], headers={'User-Agent': 'classical-search/1.0'})
        path.write_bytes(urllib.request.urlopen(req, timeout=180).read())

        samples = clap.decode_to_pcm(str(path))
        print(f'decoded: {samples.size:,} samples = {samples.size / 48000 / 60:.2f} min @48kHz mono')

        chunks = clap.chunk_waveform(samples)
        print(f'chunked: {len(chunks)} windows of 10s @ 5s hop')

        # Embed a slice from the interior rather than the whole track.
        sample_chunks = chunks[len(chunks) // 3 : len(chunks) // 3 + 6]
        results = clap.embed_chunks(sample_chunks)

    print(f'\nembedded {len(results)} chunks; showing facet calls:\n')
    for r in results:
        assert len(r['embedding']) == clap.vector_size, 'embedding width mismatch'
        labels = r['labels']
        print(f"  [{r['start']:7.1f}s - {r['end']:7.1f}s]")
        print(f"     instrumentation : {labels['instrumentation']}")
        print(f"     texture         : {labels['texture']}")
        print(f"     tempo_rhythm    : {labels['tempo_rhythm']}")
        print(f"     mood            : {labels['mood']}")

    # --- the query path: text tower must land in the same space --------------
    query_vec = clap.encode_query('a choir of many singers in a large church')
    assert len(query_vec) == clap.vector_size, 'query width mismatch'

    import numpy as np

    q = np.array(query_vec)
    sims = [float(np.dot(q, np.array(r['embedding']))) for r in results]
    print(f'\nquery "a choir of many singers in a large church" vs these chunks:')
    print(f'  cosine range {min(sims):.3f} .. {max(sims):.3f}  (best chunk #{int(np.argmax(sims))})')

    print('\nall assertions passed.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
