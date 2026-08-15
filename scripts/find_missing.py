#!/usr/bin/env python3
"""Compare a corpus batch against what is actually in Pinecone.

Ingest is not all-or-nothing: individual tracks can fail on a transient network
error, a bad decode or an LLM hiccup while the rest of the run succeeds. This
lists which tracks of a batch never made it into the audio index, and writes a
retry batch for them.

Safe to re-ingest the result: object names are content-derived, so re-running a
track replaces only itself.

Run:
  .venv/bin/python scripts/find_missing.py --corpus corpus/hour_batch.json
  .venv/bin/python scripts/find_missing.py --out corpus/retry.json
"""

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_env():
    env = ROOT / '.env'
    if not env.exists():
        return
    for line in env.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if line and not line.startswith('#') and '=' in line:
            key, value = line.split('=', 1)
            os.environ.setdefault(key.strip(), value.strip())


def indexed_source_urls(index_name: str, dimension: int) -> set:
    """Every distinct source_url present in an index.

    Pinecone has no "list all vectors" call, so this queries with a neutral
    vector and a topK large enough to cover the index. Fine at this corpus
    size; it would need pagination by metadata filter at large scale.
    """
    key = os.environ['ROCKETRIDE_PINECONE_KEY']
    headers = {'Api-Key': key, 'X-Pinecone-API-Version': '2025-04'}

    req = urllib.request.Request('https://api.pinecone.io/indexes', headers=headers)
    indexes = json.load(urllib.request.urlopen(req, timeout=30)).get('indexes', [])
    host = next((i['host'] for i in indexes if i['name'] == index_name), None)
    if not host:
        return set()

    body = json.dumps({
        'vector': [0.01] * dimension,
        'topK': 10000,
        'includeMetadata': True,
        'includeValues': False,
    }).encode()
    query = urllib.request.Request(
        f'https://{host}/query', data=body,
        headers={**headers, 'Content-Type': 'application/json'}, method='POST',
    )
    matches = json.load(urllib.request.urlopen(query, timeout=90)).get('matches', [])
    return {
        m.get('metadata', {}).get('source_url')
        for m in matches
        if m.get('metadata', {}).get('source_url')
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', default='corpus/hour_batch.json')
    ap.add_argument('--index', default=None, help='defaults to ROCKETRIDE_PINECONE_INDEX_AUDIO')
    ap.add_argument('--dimension', type=int, default=512)
    ap.add_argument('--out', default='corpus/retry.json')
    args = ap.parse_args()

    load_env()
    index = args.index or os.environ.get('ROCKETRIDE_PINECONE_INDEX_AUDIO', 'classical-clap')

    corpus = json.loads((ROOT / args.corpus).read_text(encoding='utf-8'))
    tracks = corpus['tracks']
    present = indexed_source_urls(index, args.dimension)

    missing = [t for t in tracks if t['url'] not in present]
    done = len(tracks) - len(missing)

    print(f'corpus  : {args.corpus} ({len(tracks)} tracks)')
    print(f'index   : {index} ({len(present)} distinct recordings)')
    print(f'indexed : {done}/{len(tracks)}')
    print(f'missing : {len(missing)}')
    for t in missing:
        print(f'   [{t["facet_hint"]:14}] {t["duration_sec"]/60:4.1f}m  {t["track_title"][:52]}')

    if missing:
        out = ROOT / args.out
        out.write_text(json.dumps({
            '$comment': [
                f'Tracks from {args.corpus} with no vectors in {index}.',
                'Object names are content-derived, so re-ingesting these is',
                'idempotent — each replaces only itself and fills its own gap.',
            ],
            'track_count': len(missing),
            'total_minutes': round(sum(t['duration_sec'] for t in missing) / 60, 1),
            'tracks': missing,
        }, indent=2, ensure_ascii=False), encoding='utf-8')
        print(f'\nwrote {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
