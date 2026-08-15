#!/usr/bin/env python3
"""Start the Cloud pipeline and hold it open so it can be watched and used.

Cloud rejects deployments (rrext_deploy_add is an on-prem command), so nothing
is resident there between searches -- a Cloud task exists only while something
is driving it. That is fine for cloud_layer_b, which opens its own, but it
means there is normally nothing to look at in the Cloud console.

This is the "look at it" mode: it starts the same pipeline, prints the chat
interface URL the task publishes, and blocks until interrupted. While it runs,
the task and its traces are visible at https://cloud.rocketride.ai and the URL
below serves a chat page that queries Layer B directly.

The public authorization key is minted per task, so the URL changes every run.

Run:
  .venv/bin/python scripts/cloud_console.py
  .venv/bin/python scripts/cloud_console.py --minutes 30
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))

CONSOLE = 'https://cloud.rocketride.ai'


def field(status, name, default=None):
    if isinstance(status, dict):
        return status.get(name, default)
    return getattr(status, name, default)


def interface_urls(status, host):
    """Pull the chat URL and keys out of the task's published notes.

    The engine emits them with a literal '{host}' placeholder, since it does
    not know which address a client reached it on.
    """
    out = []
    for note in field(status, 'notes', None) or []:
        note = note if isinstance(note, dict) else dict(note)
        link = (note.get('button-link') or note.get('url-link') or '').replace('{host}', host)
        if link:
            out.append((link, note.get('auth-key'), note.get('token-key')))
    return out


async def stop_task(client, spec):
    """Terminate a task this pipeline left running.

    A task outlives the client that started it, so an earlier run of this
    script -- or a Ctrl-C that skipped the cleanup -- leaves one behind, and
    use() then fails with "Pipeline is already running".
    """
    project_id, source = spec.get('project_id'), spec.get('source')
    if not project_id or not source:
        return False
    try:
        token = await client.get_task_token(project_id, source)
        if token:
            await client.terminate(token)
            return True
    except Exception:
        pass
    return False


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--minutes', type=float, default=60.0, help='how long to hold the task open')
    ap.add_argument('--pipe', default='pipelines/cloud_search_chat.pipe',
                    help='which Cloud pipeline to hold open. The browse pipeline ends in a written\n'
                         'reply, which is what the chat page can render; cloud_layer_b.pipe returns\n'
                         'documents and the page shows "No valid response received".')
    args = ap.parse_args()

    from cloud_layer_b import CLOUD_URI, load_env, substitute

    load_env()
    apikey = os.environ.get('ROCKETRIDE_APIKEY', '').strip()
    if not apikey:
        print('ROCKETRIDE_APIKEY is not set in .env — Cloud needs it.', file=sys.stderr)
        return 2

    from rocketride import RocketRideClient

    client = RocketRideClient(uri=CLOUD_URI, auth=apikey)
    resolved = substitute(json.loads((ROOT / args.pipe).read_text(encoding='utf-8')))
    token = None
    try:
        info = await client.connect()
        who = info.get('email') if isinstance(info, dict) else ''
        team = info.get('defaultTeam') if isinstance(info, dict) else ''

        await stop_task(client, resolved)
        result = await client.use(pipeline=resolved, pipelineTraceLevel='summary')
        token = result['token'] if isinstance(result, dict) else result

        # The task needs a moment to register its endpoint before the notes
        # carrying the interface URL appear.
        await asyncio.sleep(6)
        status = await client.get_task_status(token)

        print(f'\n  RocketRide Cloud  {CLOUD_URI}')
        print(f'  account           {who}')
        print(f'  team              {team}')
        print(f'  pipeline          {resolved.get("name")}')
        print(f'  project_id        {resolved.get("project_id")}')
        print(f'  task token        {token}')
        print(f'  state             {field(status, "status") or field(status, "state")}')

        print(f'\n  Console (log in as {who}):')
        print(f'    {CONSOLE}')

        for link, auth, private in interface_urls(status, CLOUD_URI):
            print('\n  Chat interface for this task:')
            print(f'    {link}')
            if auth:
                print(f'    public auth  {auth}   (regenerated per task)')
            if private:
                print(f'    private token {private}')

        warnings = field(status, 'warnings', None) or []
        if warnings:
            print('\n  Cloud-side warnings:')
            for w in warnings:
                print(f'    {w}')

        print(f'\n  Holding the task open for {args.minutes:g} minute(s). Ctrl-C to stop.\n')
        await asyncio.sleep(args.minutes * 60)
    except KeyboardInterrupt:
        print('\nstopping.')
    finally:
        if token:
            try:
                await client.terminate(token)
            except Exception:
                pass
        try:
            await client.disconnect()
        except Exception:
            pass
    return 0


if __name__ == '__main__':
    try:
        sys.exit(asyncio.run(main()))
    except KeyboardInterrupt:
        sys.exit(130)
