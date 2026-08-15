#!/usr/bin/env python3
"""Drive the ingest pipeline over the seed corpus.

Sends track URLs to the running engine's ingest pipeline. The engine does the
work: streaming, decoding, embedding, describing and storing. Nothing is
downloaded here and nothing is written to disk.

Tasks are started with pipelineTraceLevel='summary' because FLOW traces are OFF
by default -- without it the extension's trace view stays empty for the run and
there is no way to see which node a failure came from.

Run:
  .venv/bin/python scripts/ingest.py --limit 5      # smoke test
  .venv/bin/python scripts/ingest.py                # the whole corpus
"""

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_env():
    """Load .env into the process. The Python client reads os.environ."""
    env_path = ROOT / '.env'
    if not env_path.exists():
        print('no .env found', file=sys.stderr)
        return
    for line in env_path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, value = line.split('=', 1)
        os.environ.setdefault(key.strip(), value.strip())


RUNNING, COMPLETED, CANCELLED = 3, 5, 6


def _batch_name(batch):
    """Stable, content-derived object name for a batch of tracks.

    Must be a function of the tracks, not of their position in the run: the
    engine turns the name into a deterministic objectId and stores replace by
    objectId, so a positional name ('batch-0000.txt') makes each run overwrite
    the last one's data. Hashing the URLs makes re-ingest idempotent per track.
    """
    digest = hashlib.sha1('\n'.join(t['url'] for t in batch).encode('utf-8')).hexdigest()[:16]
    if len(batch) == 1:
        # Readable in the canvas and in Pinecone's `parent` metadata.
        stem = re.sub(r'[^A-Za-z0-9._-]+', '_', batch[0]['track_title'])[:48].strip('_')
        return f'{stem}-{digest}.txt'
    return f'batch-{digest}.txt'


async def wait_until_ready(client, token, timeout=900, poll=10):
    """Block until the task leaves INITIALIZING.

    First run of a session loads the CLAP checkpoint into the engine's Python,
    which takes minutes. Sending before that finishes fails obscurely.
    """
    waited = 0
    while waited < timeout:
        status = await client.get_task_status(token)
        state = status.state if hasattr(status, 'state') else status.get('state')
        note = (status.status if hasattr(status, 'status') else status.get('status')) or ''
        if state in (RUNNING, COMPLETED, CANCELLED):
            print(f'  pipeline ready ({note})\n')
            return
        print(f'  waiting for pipeline ({note or "initializing"}) ...')
        await asyncio.sleep(poll)
        waited += poll
    raise RuntimeError(f'pipeline still initializing after {timeout}s')


async def wait_for_completion(client, token, expected, idle_limit=40, poll=15, settle_polls=8):
    """Block until the task has actually finished the work it was given.

    A webhook-source task does not end on its own -- it stays RUNNING waiting
    for more input -- so 'done' has to be inferred from progress going quiet,
    and then the task is terminated explicitly.

    Embedding a single track takes minutes on MPS, so the idle window is
    generous: mistaking a slow chunk batch for completion would truncate the
    ingest silently, which is far worse than waiting too long.
    """
    last_progress = None
    idle_polls = 0

    while True:
        await asyncio.sleep(poll)
        status = await client.get_task_status(token)
        state = status.state if hasattr(status, 'state') else status.get('state')
        done = status.completedCount if hasattr(status, 'completedCount') else status.get('completedCount', 0)
        failed = status.failedCount if hasattr(status, 'failedCount') else status.get('failedCount', 0)
        errors = (status.errors if hasattr(status, 'errors') else status.get('errors')) or []
        current = (status.currentObject if hasattr(status, 'currentObject') else status.get('currentObject')) or ''

        print(f'  state={state} completed={done} failed={failed}'
              + (f'  [{current[-58:]}]' if current else ''))

        for message in errors[-3:]:
            print(f'    ERROR: {message}')

        if state in (COMPLETED, CANCELLED):
            return status

        progress = (done, failed)
        idle_polls = idle_polls + 1 if progress == last_progress else 0
        last_progress = progress

        # completedCount ticks over when the SOURCE OBJECT is done, but work
        # continues downstream: section_group only emits on close, then every
        # section is described, embedded and upserted. Terminating 20s after
        # the object completed cut a 153-chunk track off at 26 vectors. Wait
        # for a long quiet period before pulling the plug.
        if done + failed >= expected and idle_polls >= settle_polls:
            print(f'  all tracks accounted for and quiet for {idle_polls * poll}s; terminating task')
            await client.terminate(token)
            return await client.get_task_status(token)

        if idle_polls * poll >= idle_limit * poll:
            print(f'  no progress for {idle_polls * poll}s; terminating task')
            await client.terminate(token)
            return await client.get_task_status(token)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0, help='ingest only the first N tracks (0 = all)')
    ap.add_argument('--batch', type=int, default=4, help='tracks per pipeline send')
    ap.add_argument('--corpus', default='corpus/seed.json')
    ap.add_argument('--pipe', default='pipelines/ingest.pipe')
    ap.add_argument('--trace', default='summary', choices=['none', 'metadata', 'summary', 'full'])
    args = ap.parse_args()

    load_env()

    try:
        from rocketride import RocketRideClient
    except ImportError:
        print('rocketride client not installed — run: .venv/bin/pip install rocketride', file=sys.stderr)
        return 1

    corpus = json.loads((ROOT / args.corpus).read_text(encoding='utf-8'))
    tracks = corpus['tracks']
    if args.limit:
        # Take a spread across facets rather than the first N, which would all
        # come from one facet and prove nothing about the rest.
        by_facet = {}
        for track in tracks:
            by_facet.setdefault(track['facet_hint'], []).append(track)
        picked, index = [], 0
        while len(picked) < args.limit and any(by_facet.values()):
            for facet in list(by_facet):
                if by_facet[facet] and len(picked) < args.limit:
                    picked.append(by_facet[facet].pop(0))
            index += 1
            if index > len(tracks):
                break
        tracks = picked

    minutes = sum(t['duration_sec'] for t in tracks) / 60
    print(f'ingesting {len(tracks)} tracks ({minutes:.0f} min, ~{int(minutes * 60 / 5):,} chunks)')
    print(f'engine    : {os.environ.get("ROCKETRIDE_URI")}')
    print(f'trace     : {args.trace}\n')

    client = RocketRideClient()
    started = time.monotonic()
    try:
        await client.connect()
        result = await client.use(filepath=str(ROOT / args.pipe), pipelineTraceLevel=args.trace)
        token = result['token']
        print(f'pipeline token: {token}')

        # The pipeline is not ready the moment use() returns. clap_embed loads a
        # ~2 GB checkpoint in beginGlobal, so the task sits in INITIALIZING
        # ("Loading CLAP") for a while; sending into it during that window is
        # what produced the opaque "'utf-8' codec can't decode byte 0xb7"
        # failure from pipe.close().
        await wait_until_ready(client, token)

        for offset in range(0, len(tracks), args.batch):
            batch = tracks[offset : offset + args.batch]
            # archive_audio accepts a JSON array of {url, ...}; the extra fields
            # ride along into chunk metadata and the description prompt.
            payload = json.dumps(
                [
                    {
                        'url': t['url'],
                        'track_title': t['track_title'],
                        'album_title': t['album_title'],
                        'creators': t['creators'],
                        'year': t['year'],
                        'source_item': t['source_item'],
                    }
                    for t in batch
                ]
            )
            # mimetype MUST be forced to text/plain. send() auto-detects, and a
            # JSON string is detected as application/json, which the webhook
            # routes to its `json` lane -- archive_audio listens on `text`, so
            # the payload was accepted, counted as completed, and silently
            # dropped, leaving an empty pipeflow and an empty index.
            # archive_audio parses the JSON itself, so the content still carries
            # the per-track metadata.
            # The object NAME determines its objectId (a deterministic UUID5),
            # and stores replace-by-objectId. Naming sends 'batch-0000.txt'
            # meant run 2's first batch silently deleted run 1's first batch --
            # a 153-vector track was replaced by an 8-vector one. Naming by
            # content instead makes ingest idempotent per track and safe to
            # resume: re-ingesting a track replaces only itself.
            name = _batch_name(batch)
            try:
                await client.send(
                    token,
                    payload,
                    objinfo={'name': name},
                    mimetype='text/plain',
                )
            except Exception as exc:
                # send() decodes the pipeline's return value as UTF-8. An
                # ingest pipeline has no response node, so what comes back is
                # not text and this raises intermittently
                # ("'utf-8' codec can't decode byte 0xa3 ...").
                # The submission itself succeeded -- verified repeatedly: the
                # task goes on to fetch, embed and upsert the whole track. Real
                # progress is read from task status below, which is the
                # authoritative source, so this is logged and not fatal.
                if 'codec can' not in str(exc):
                    raise
                print(f'  (ignoring non-text pipeline response: {exc})')
            done = min(offset + args.batch, len(tracks))
            elapsed = time.monotonic() - started
            print(f'  sent {done}/{len(tracks)} tracks  ({elapsed / 60:.1f} min elapsed)')

        # send() only QUEUES work. Disconnecting here tears the task down
        # mid-flight: the first run of this script exited 0.9 minutes after
        # submitting 38 minutes of audio, having written nothing, because the
        # task was still in RUNNING (state 3) when the client went away.
        print('\nwaiting for the pipeline to drain ...')
        status = await wait_for_completion(client, token, len(tracks))
        _report(status)
    finally:
        await client.disconnect()

    print(f'done in {(time.monotonic() - started) / 60:.1f} min')
    return 0


def _report(status):
    """Print the final tally, including anything the engine complained about."""
    def field(name, default=None):
        return getattr(status, name, None) if hasattr(status, name) else status.get(name, default)

    print(f'\nfinal state   : {field("state")}')
    print(f'completed     : {field("completedCount", 0)}')
    print(f'failed        : {field("failedCount", 0)}')
    for label in ('errors', 'warnings'):
        messages = field(label) or []
        if messages:
            print(f'{label}:')
            for message in messages[:10]:
                print(f'  - {message}')


if __name__ == '__main__':
    sys.exit(asyncio.run(main()))
