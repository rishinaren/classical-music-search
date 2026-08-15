#!/usr/bin/env python3
"""Put the pipelines into RocketRide Cloud's project store so the canvas can open them.

Cloud's Pipeline Builder does not read this machine. Its sidebar lists whatever
is in the server-side project store (`.projects/`, reached over the fs_* API),
which is why the Builder looks empty even while a task of ours is running. This
uploads the .pipe files there.

Secrets are NOT uploaded by default. The files are written with their
${ROCKETRIDE_*} placeholders intact, so nothing leaves this machine that a
RocketRide-side disk would then be holding in plaintext. The consequence is
that a pipeline launched from the Cloud canvas will fail on authentication --
Cloud has no .env to expand them from. Fill the keys into the node forms there,
or pass --with-secrets to bake them in, having decided that is acceptable.

Run:
  .venv/bin/python scripts/cloud_publish.py --list
  .venv/bin/python scripts/cloud_publish.py
  .venv/bin/python scripts/cloud_publish.py --with-secrets
  .venv/bin/python scripts/cloud_publish.py --remove "Classical search - browse (Cloud).pipe"
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))

# Uploaded for visibility as well as for running: query_hybrid is the whole
# architecture, and seeing where it stops being stock is the point of looking
# at it. Its three custom components have no counterpart on Cloud and will
# render as unknown providers there -- that is the honest picture, not a fault.
PIPELINES = [
    'pipelines/cloud_search_chat.pipe',
    'pipelines/cloud_layer_b.pipe',
    'pipelines/query_hybrid.pipe',
]


def store_name(spec, path):
    """Name the file by the pipeline, since that is what the sidebar shows."""
    name = (spec.get('name') or Path(path).stem).strip()
    for bad in '/\\:':
        name = name.replace(bad, '-')
    return f'{name}.pipe'


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', action='store_true', help='show what is already in the store')
    ap.add_argument('--remove', metavar='NAME', help='delete one file from the store')
    ap.add_argument('--with-secrets', action='store_true',
                    help='expand ${ROCKETRIDE_*} before uploading — writes API keys to RocketRide-side storage')
    args = ap.parse_args()

    from cloud_layer_b import CLOUD_URI, load_env, substitute

    load_env()
    apikey = os.environ.get('ROCKETRIDE_APIKEY', '').strip()
    if not apikey:
        print('ROCKETRIDE_APIKEY is not set in .env — Cloud needs it.', file=sys.stderr)
        return 2

    from rocketride import PROJECT_DIR, RocketRideClient

    client = RocketRideClient(uri=CLOUD_URI, auth=apikey)
    try:
        info = await client.connect()
        who = info.get('email') if isinstance(info, dict) else ''
        print(f'cloud: {CLOUD_URI}  ({who})')
        print(f'store: {PROJECT_DIR}\n')

        if args.remove:
            await client.fs_delete(f'{PROJECT_DIR}/{args.remove}')
            print(f'removed {args.remove}\n')

        if not args.list and not args.remove:
            if args.with_secrets:
                print('WARNING: uploading with credentials expanded — the OpenAI and Pinecone')
                print('         keys will sit in plaintext in RocketRide-side storage.\n')
            for rel in PIPELINES:
                spec = json.loads((ROOT / rel).read_text(encoding='utf-8'))
                payload = substitute(spec) if args.with_secrets else spec
                name = store_name(spec, rel)
                await client.fs_write_json(f'{PROJECT_DIR}/{name}', payload)
                providers = {c.get('provider') for c in spec.get('components', [])}
                print(f'  uploaded  {name}')
                print(f'            {len(spec.get("components", []))} components: {", ".join(sorted(providers))}')

        listing = await client.fs_list_dir(PROJECT_DIR)
        entries = listing.get('entries', listing) if isinstance(listing, dict) else listing
        print(f'\nproject store now holds:')
        for entry in entries or []:
            if isinstance(entry, dict):
                print(f'  {entry.get("name") or entry}   {entry.get("size", "")}')
            else:
                print(f'  {entry}')
    finally:
        try:
            await client.disconnect()
        except Exception:
            pass
    return 0


if __name__ == '__main__':
    sys.exit(asyncio.run(main()))
