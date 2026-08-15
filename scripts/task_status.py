#!/usr/bin/env python3
"""Inspect or terminate the pipeline task currently running on the engine.

A task outlives the client that started it: disconnecting does NOT stop it, and
while one is alive `use()` on the same pipeline fails with "Pipeline is already
running". This is how you see what it is doing, and how you clear it.

Run:
  .venv/bin/python scripts/task_status.py                  # show status
  .venv/bin/python scripts/task_status.py --terminate      # stop it
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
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


def get(status, name, default=None):
    if hasattr(status, name):
        return getattr(status, name)
    if isinstance(status, dict):
        return status.get(name, default)
    return default


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pipe', default='pipelines/ingest.pipe')
    ap.add_argument('--terminate', action='store_true')
    args = ap.parse_args()

    load_env()
    from rocketride import RocketRideClient

    spec = json.loads((ROOT / args.pipe).read_text(encoding='utf-8'))
    project_id = spec['project_id']
    source = spec['source']

    client = RocketRideClient()
    try:
        await client.connect()
        token = await client.get_task_token(project_id, source)
        if not token:
            print(f'no running task for project {project_id} source {source}')
            return 0
        print(f'token: {token}')

        status = await client.get_task_status(token)
        state = get(status, 'state')
        print(f'state         : {state} ({STATES.get(state, "?")})')
        print(f'status        : {get(status, "status")}')
        print(f'completed     : {get(status, "completedCount", 0)}   failed: {get(status, "failedCount", 0)}')
        print(f'total         : {get(status, "totalCount", 0)}')
        print(f'current       : {get(status, "currentObject")}')
        print(f'exitCode      : {get(status, "exitCode")}  {get(status, "exitMessage") or ""}')

        for label in ('errors', 'warnings', 'notes'):
            messages = get(status, label) or []
            if messages:
                print(f'{label} ({len(messages)}):')
                for message in messages[:12]:
                    print(f"  - {str(message)}")

        flow = get(status, 'pipeflow')
        if flow is not None:
            data = flow.model_dump() if hasattr(flow, 'model_dump') else flow
            if data:
                print('pipeflow:')
                print('  ' + json.dumps(data, default=str)[:1200])

        if args.terminate:
            await client.terminate(token)
            print('\nterminated.')
    finally:
        await client.disconnect()
    return 0


if __name__ == '__main__':
    sys.exit(asyncio.run(main()))
