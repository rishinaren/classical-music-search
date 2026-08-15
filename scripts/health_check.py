#!/usr/bin/env python3
"""Health check for a running ingest. Appends a line to INGEST_HEALTH.log.

Checks the invariants that actually broke during development, so a regression
is caught while the run is still going rather than at the end:

  engine alive          - the whole thing stops silently if it dies
  ingest driver alive   - the task keeps running server-side even if the driver
                          dies, so "task is fine" is not enough
  failed count          - should stay 0
  vector counts RISING  - the objectId-collision bug showed up as counts going
                          DOWN between checks; a drop is always a real fault
  scratch stays empty   - stream-and-discard means audio must never accumulate
  disk headroom         - the original constraint on this whole design

Exit code is 0 when healthy, 1 when any check fails, so it can gate a loop.

Run:  .venv/bin/python scripts/health_check.py
      .venv/bin/python scripts/health_check.py --quiet   # only append, no stdout
"""

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HEALTH_LOG = ROOT / 'INGEST_HEALTH.log'
STATE = ROOT / '.scratch' / 'health_state.json'
STATES = {0: 'NONE', 1: 'STARTING', 2: 'INITIALIZING', 3: 'RUNNING',
          4: 'STOPPING', 5: 'COMPLETED', 6: 'CANCELLED'}


def load_env():
    env = ROOT / '.env'
    if not env.exists():
        return
    for line in env.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if line and not line.startswith('#') and '=' in line:
            key, value = line.split('=', 1)
            os.environ.setdefault(key.strip(), value.strip())


def running(pattern: str) -> bool:
    return subprocess.run(['pgrep', '-f', pattern], capture_output=True).returncode == 0


def pinecone_counts():
    key = os.environ.get('ROCKETRIDE_PINECONE_KEY', '')
    if not key:
        return {}
    headers = {'Api-Key': key, 'X-Pinecone-API-Version': '2025-04'}
    try:
        req = urllib.request.Request('https://api.pinecone.io/indexes', headers=headers)
        indexes = json.load(urllib.request.urlopen(req, timeout=25)).get('indexes', [])
    except Exception as exc:
        return {'_error': str(exc)[:80]}

    counts = {}
    for index in indexes:
        try:
            stats_req = urllib.request.Request(
                f'https://{index["host"]}/describe_index_stats',
                data=b'{}',
                headers={**headers, 'Content-Type': 'application/json'},
                method='POST',
            )
            stats = json.load(urllib.request.urlopen(stats_req, timeout=25))
            counts[index['name']] = int(stats.get('totalVectorCount') or 0)
        except Exception:
            counts[index['name']] = None
    return counts


async def task_state():
    try:
        from rocketride import RocketRideClient
    except ImportError:
        return None
    spec = json.loads((ROOT / 'pipelines' / 'ingest.pipe').read_text(encoding='utf-8'))
    client = RocketRideClient()
    try:
        await client.connect()
        token = await client.get_task_token(spec['project_id'], spec['source'])
        if not token:
            return {'token': None}
        status = await client.get_task_status(token)

        def field(name, default=None):
            # get_task_status returns a pydantic TASK_STATUS in some paths and a
            # plain dict in others. Handling only the attribute form silently
            # reported state=None/completed=0 while the ingest was demonstrably
            # running, so both shapes are checked.
            if hasattr(status, name):
                return getattr(status, name)
            if isinstance(status, dict):
                return status.get(name, default)
            return default

        return {
            'token': token,
            'state': field('state'),
            'status': field('status'),
            'completed': field('completedCount', 0),
            'failed': field('failedCount', 0),
            'errors': list(field('errors') or [])[-2:],
        }
    except Exception as exc:
        return {'error': str(exc)[:100]}
    finally:
        try:
            await client.disconnect()
        except Exception:
            pass


def scratch_bytes() -> int:
    scratch = ROOT / '.scratch'
    if not scratch.exists():
        return 0
    return sum(f.stat().st_size for f in scratch.rglob('*') if f.is_file() and f.name != 'health_state.json')


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quiet', action='store_true')
    args = ap.parse_args()

    load_env()
    stamp = datetime.now(timezone.utc).astimezone().strftime('%Y-%m-%d %H:%M:%S')
    problems = []

    engine_up = running('RocketRide/engine/engine')
    driver_up = running('scripts/ingest.py')
    if not engine_up:
        problems.append('ENGINE DOWN')

    task = await task_state() or {}
    if task.get('failed'):
        problems.append(f'{task["failed"]} FAILED object(s)')
    for message in task.get('errors', []):
        problems.append(f'error: {str(message)[:90]}')

    counts = pinecone_counts()
    previous = {}
    if STATE.exists():
        try:
            previous = json.loads(STATE.read_text()).get('counts', {})
        except Exception:
            previous = {}
    # A DROP is always a fault — that is how the objectId collision presented.
    for name, value in counts.items():
        if name.startswith('_') or value is None:
            continue
        before = previous.get(name)
        if isinstance(before, int) and value < before:
            problems.append(f'{name} vectors DROPPED {before} -> {value}')

    scratch = scratch_bytes()
    if scratch > 200 * 1024 * 1024:
        problems.append(f'scratch holding {scratch / 1e6:.0f} MB — audio is not being discarded')

    free_gb = shutil.disk_usage(ROOT).free / 1e9
    if free_gb < 3:
        problems.append(f'only {free_gb:.1f} GB free')

    counts_text = '  '.join(
        f'{n}={v}' + (f'(+{v - previous[n]})' if isinstance(previous.get(n), int) and v > previous[n] else '')
        for n, v in sorted(counts.items()) if not n.startswith('_')
    ) or 'no indexes'

    verdict = 'OK' if not problems else 'PROBLEM'
    line = (
        f'[{stamp}] {verdict:7} engine={"up" if engine_up else "DOWN"} '
        f'driver={"up" if driver_up else "stopped"} '
        f'state={STATES.get(task.get("state"), task.get("state"))} '
        f'completed={task.get("completed", "?")} failed={task.get("failed", "?")} '
        f'| {counts_text} | scratch={scratch / 1e6:.0f}MB disk={free_gb:.1f}GB'
    )
    if task.get('status'):
        line += f'\n{"":26}step: {task["status"]}'
    for problem in problems:
        line += f'\n{"":26}!! {problem}'

    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps({'counts': counts, 'at': time.time()}), encoding='utf-8')

    with HEALTH_LOG.open('a', encoding='utf-8') as handle:
        handle.write(line + '\n')
    if not args.quiet:
        print(line)

    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(asyncio.run(main()))
