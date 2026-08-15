#!/usr/bin/env python3
"""Build a facet-balanced seed corpus from the Internet Archive.

Source pool: collection:unlockedrecordings AND subject:(classical)
  ~13,700 digitised LPs (largely Boston Public Library vinyl, 1950s-60s).
  Sampled 40/40 items had streamable per-movement MP3s and no access
  restriction; mean 8.8 tracks and 65 minutes per item.

Why balance by facet rather than sample at random: a random draw from this pool
is ~44% symphony/orchestra and ~23% opera, which would leave the harpsichord,
organ, early-music and brass terms in vocab/facets.json with no positive
examples. Retrieval failures would then be indistinguishable from corpus gaps.
We deliberately over-sample the rare facets so every vocabulary term is
exercised.

'facet_hint' records WHICH query surfaced a track. It is a provenance note for
evaluation only -- it is a search-metadata guess, not ground truth, and is never
fed to CLAP or to the description LLM. Actual facet labels come from CLAP
scoring at ingest time.

Audio is never downloaded here. This writes URLs only; the ingest pipeline
streams and discards.
"""

import argparse
import json
import random
import re
import sys
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

POOL = 'collection:unlockedrecordings AND subject:(classical)'

# Query per facet. Keys mirror the facets in vocab/facets.json so coverage is
# auditable against the vocabulary.
FACET_QUERIES = {
    'harpsichord': 'harpsichord OR clavecin OR virginal',
    'pipe_organ': 'organ AND (bach OR toccata OR chorale OR fugue OR prelude)',
    'choral': 'choral OR requiem OR cantata OR mass OR chorus OR motet',
    'solo_cello': 'cello OR violoncello',
    'solo_violin': 'violin AND (sonata OR partita OR concerto OR caprice)',
    'solo_piano': 'piano AND (sonata OR nocturne OR prelude OR etude OR impromptu)',
    'string_quartet': 'quartet OR quintet OR trio',
    'orchestral': 'symphony OR orchestra OR overture',
    'winds': 'flute OR oboe OR clarinet OR bassoon OR woodwind',
    'brass': 'trumpet OR horn OR brass OR trombone',
    'early_music': 'madrigal OR consort OR viol OR lute OR renaissance OR baroque',
    'voice': 'opera OR aria OR lieder OR song cycle',
    'guitar_harp': 'guitar OR harp',
}

SEARCH_URL = 'https://archive.org/advancedsearch.php'
META_URL = 'https://archive.org/metadata/'
UA = {'User-Agent': 'classical-search-corpus-builder/1.0'}

# Tracks shorter than this yield too few 10s chunks to be worth a section.
MIN_TRACK_SEC = 45.0


def _get(url: str, timeout: int = 60):
    return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout))


def search(query: str, rows: int = 0, fields=('identifier', 'title', 'date', 'creator')):
    params = [('q', query), ('rows', str(rows)), ('output', 'json')]
    params += [('fl[]', f) for f in fields]
    return _get(f'{SEARCH_URL}?{urllib.parse.urlencode(params)}')['response']


def duration_sec(value) -> float:
    """archive.org reports length as seconds ('248.23') or as 'M:SS'/'H:MM:SS'."""
    if value is None:
        return 0.0
    text = str(value)
    if ':' in text:
        try:
            parts = [float(p) for p in text.split(':')]
        except ValueError:
            return 0.0
        if len(parts) == 2:
            return parts[0] * 60 + parts[1]
        if len(parts) == 3:
            return parts[0] * 3600 + parts[1] * 60 + parts[2]
        return 0.0
    try:
        return float(text)
    except ValueError:
        return 0.0


def spread(items: list, count: int) -> list:
    """Take `count` items spread evenly across the list.

    Movements of one work sit adjacent in a tracklist, so taking the first N
    would return four movements of the same piece. Spreading samples different
    works and different musical characters from the same record.
    """
    if len(items) <= count:
        return items
    step = len(items) / count
    return [items[int(i * step)] for i in range(count)]


def clean_title(name: str) -> str:
    """'disc1/01.03. Suite N° 1 In G Major, BWV.1007: Courante.mp3' -> readable title."""
    base = re.sub(r'\.mp3$', '', name.split('/')[-1], flags=re.IGNORECASE)
    return re.sub(r'^\d+[\.\-_ ]+(\d+[\.\-_ ]+)?', '', base).strip() or base


def fetch_item(identifier: str, facet: str, per_item: int):
    """Return track dicts for one archive.org item, or [] if unusable."""
    try:
        meta = _get(f'{META_URL}{identifier}')
    except Exception as exc:
        print(f'    ! {identifier}: {exc}', file=sys.stderr)
        return []

    md = meta.get('metadata', {})
    if str(md.get('access-restricted-item', 'no')).lower() == 'true':
        return []

    mp3s = [f for f in meta.get('files', []) if f.get('format') == 'VBR MP3']
    usable = [f for f in mp3s if duration_sec(f.get('length')) >= MIN_TRACK_SEC]
    if not usable:
        return []

    creator = md.get('creator', [])
    if isinstance(creator, str):
        creator = [creator]

    tracks = []
    for f in spread(usable, per_item):
        name = f['name']
        tracks.append(
            {
                'id': f'{identifier}::{name}',
                'url': f'https://archive.org/download/{identifier}/{urllib.parse.quote(name)}',
                'track_title': clean_title(name),
                'album_title': md.get('title', ''),
                'creators': creator,
                'year': str(md.get('date', '') or '')[:4],
                'source_item': identifier,
                'duration_sec': round(duration_sec(f.get('length')), 1),
                'facet_hint': facet,
            }
        )
    return tracks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', type=int, default=300, help='approximate total track count')
    ap.add_argument('--per-item', type=int, default=4, help='tracks taken from each record')
    ap.add_argument('--seed', type=int, default=20260814, help='fixed seed keeps the corpus reproducible')
    ap.add_argument('--out', default='corpus/seed.json')
    args = ap.parse_args()

    rng = random.Random(args.seed)
    facets = list(FACET_QUERIES)
    tracks_per_facet = max(1, args.target // len(facets))
    items_per_facet = max(1, -(-tracks_per_facet // args.per_item))  # ceil

    print(f'pool: {POOL}')
    print(f'total classical items: {search(POOL)["numFound"]}')
    print(f'target ~{args.target} tracks across {len(facets)} facets')
    print(f'  -> {items_per_facet} records/facet x {args.per_item} tracks = ~{tracks_per_facet}/facet\n')

    # Pick candidate identifiers per facet, oversampling so items that turn out
    # unusable can be replaced without a second search round-trip.
    plan, claimed = [], set()
    for facet, terms in FACET_QUERIES.items():
        found = search(f'{POOL} AND ({terms})', rows=items_per_facet * 6)
        docs = found['docs']
        rng.shuffle(docs)
        picked = 0
        for doc in docs:
            if picked >= items_per_facet:
                break
            ident = doc['identifier']
            if ident in claimed:  # an item can match several facets; count it once
                continue
            claimed.add(ident)
            plan.append((ident, facet))
            picked += 1
        print(f'  {facet:15} {found["numFound"]:6} items available -> queued {picked}')

    print(f'\nfetching metadata for {len(plan)} records ...')
    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(lambda p: fetch_item(p[0], p[1], args.per_item), plan))

    tracks = [t for group in results for t in group]
    by_facet = Counter(t['facet_hint'] for t in tracks)
    total_min = sum(t['duration_sec'] for t in tracks) / 60

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                '$comment': [
                    'Facet-balanced seed corpus. Audio is streamed and discarded at ingest;',
                    'only vectors and these URLs are persisted. facet_hint records which',
                    'search surfaced the track and is provenance for evaluation only --',
                    'real facet labels come from CLAP scoring at ingest time.',
                ],
                'pool': POOL,
                'seed': args.seed,
                'track_count': len(tracks),
                'total_minutes': round(total_min, 1),
                'tracks_by_facet': dict(sorted(by_facet.items())),
                'tracks': tracks,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding='utf-8',
    )

    print(f'\nwrote {out_path} — {len(tracks)} tracks, {total_min:.0f} min ({total_min / 60:.1f} h)')
    print(f'records used: {len(set(t["source_item"] for t in tracks))}')
    for facet, n in sorted(by_facet.items()):
        print(f'  {facet:15} {n:4} tracks')
    hop = 5
    print(f'\nestimated 10s chunks @ {hop}s hop: {int(total_min * 60 / hop):,}')


if __name__ == '__main__':
    main()
