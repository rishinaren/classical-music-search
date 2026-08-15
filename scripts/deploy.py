#!/usr/bin/env python3
"""Register the search pipeline as a persistent deployment on the engine.

Difference from scripts/search.py: that starts a task, asks one question and
tears it down. A deployment stays resident on the engine, so the pipeline is a
standing, API-callable endpoint — the "turn the whole search into one HTTP
endpoint the app can call" goal — instead of something a script has to boot
each time.

This deploys to WHICHEVER engine ROCKETRIDE_URI points at. That is a
self-hosted engine by necessity: the pipeline needs six custom nodes loaded
from local_nodes/ via --node_path, and RocketRide Cloud has no mechanism to
install custom nodes. Run the engine with --public to make this reachable from
other machines.

Run:
  .venv/bin/python scripts/deploy.py --list
  .venv/bin/python scripts/deploy.py --add pipelines/query.pipe
  .venv/bin/python scripts/deploy.py --remove <project_id>
"""

import argparse
import asyncio
import json
import os
import sys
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


def substitute(value):
    """Expand ${ROCKETRIDE_*} the way the engine does when loading a .pipe.

    A deployment is stored server-side, so it cannot rely on the caller's
    environment being present later — the values are baked in at deploy time.
    """
    if isinstance(value, str):
        out = value
        for name, val in os.environ.items():
            if name.startswith('ROCKETRIDE_'):
                out = out.replace('${' + name + '}', val)
        return out
    if isinstance(value, dict):
        return {k: substitute(v) for k, v in value.items()}
    if isinstance(value, list):
        return [substitute(v) for v in value]
    return value


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--add', metavar='PIPE', help='deploy a .pipe file')
    ap.add_argument('--remove', metavar='PROJECT_ID')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--schedule', default=None, help="cron, e.g. '0/15 * * * *'")
    args = ap.parse_args()

    load_env()
    from rocketride import RocketRideClient

    client = RocketRideClient()
    try:
        await client.connect()
        print(f'engine: {os.environ.get("ROCKETRIDE_URI")}\n')

        if args.add:
            spec = json.loads((ROOT / args.add).read_text(encoding='utf-8'))
            resolved = substitute(spec)
            kwargs = {'pipeline': resolved}
            if args.schedule:
                kwargs['schedule'] = args.schedule
            result = await client.deploy.add(**kwargs)
            print('deployed:')
            print('  ' + json.dumps(result, indent=2, default=str)[:800])

        if args.remove:
            await client.deploy.remove(args.remove)
            print(f'removed {args.remove}')

        deployments = await client.deploy.list()
        items = deployments if isinstance(deployments, list) else (deployments or {}).get('deployments', [])
        print(f'\n{len(items)} deployment(s) on this engine:')
        for item in items:
            if not isinstance(item, dict):
                print(f'  {item}')
                continue
            # Identity lives on the nested pipeline, not at the top level; the
            # top level carries only lifecycle fields.
            pipeline = item.get('pipeline') or {}
            print(f'  {pipeline.get("name") or "(unnamed)"}')
            print(f'     project_id : {pipeline.get("project_id")}')
            print(f'     source     : {pipeline.get("source")}')
            for key in ('state', 'schedule', 'userId'):
                if item.get(key) is not None:
                    print(f'     {key:11}: {item.get(key)}')
    finally:
        await client.disconnect()
    return 0


if __name__ == '__main__':
    sys.exit(asyncio.run(main()))
