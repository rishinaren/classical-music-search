#!/usr/bin/env python3
"""Query the search pipeline and print the returned 20-second excerpts.

Run:
  .venv/bin/python scripts/search.py "something sad and lonely for a rainy day"
  .venv/bin/python scripts/search.py --trace full "a fast harpsichord dance"
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_env():
    env_path = ROOT / '.env'
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, value = line.split('=', 1)
        os.environ.setdefault(key.strip(), value.strip())


def show(index: int, doc: dict):
    meta = doc.get('metadata', {}) or {}
    title = meta.get('track_title') or meta.get('album_title') or '(untitled)'
    creators = meta.get('creators') or []
    if isinstance(creators, list):
        creators = ', '.join(creators)
    start = meta.get('clip_start_sec')
    end = meta.get('clip_end_sec')
    layers = meta.get('matched_layers') or []

    print(f'\n{index}. {title}')
    if creators:
        print(f'   {creators}' + (f'  ({meta["year"]})' if meta.get('year') else ''))
    if start is not None:
        mm, ss = divmod(int(start), 60)
        print(f'   clip: {mm}:{ss:02d} – {int(end) // 60}:{int(end) % 60:02d}  ({end - start:.0f}s)')
    print(f'   matched: {", ".join(layers) if layers else "?"}   score: {doc.get("score", 0):.5f}')

    instruments = meta.get('facet_instrumentation')
    if instruments:
        print(f'   sounds like: {instruments if isinstance(instruments, str) else ", ".join(instruments)}')
    if doc.get('page_content'):
        text = ' '.join(doc['page_content'].split())
        print(f'   {text[:190]}')
    if meta.get('play_url'):
        print(f'   {meta["play_url"]}')


async def stop_running(client, pipe_path):
    """Terminate a task this pipeline left running from an earlier invocation.

    Needs the .pipe to carry a project_id: get_task_token takes
    (project_id, source) and there is no way to enumerate tasks without one.
    """
    try:
        spec = json.loads(Path(pipe_path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return False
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
    ap.add_argument('query', nargs='+', help='what you want to hear, in plain language')
    ap.add_argument('--pipe', default='pipelines/query.pipe')
    ap.add_argument('--trace', default='summary', choices=['none', 'metadata', 'summary', 'full'])
    ap.add_argument('--json', action='store_true', help='print the raw response')
    args = ap.parse_args()

    load_env()
    query = ' '.join(args.query)

    try:
        from rocketride import RocketRideClient
        from rocketride.schema import Question
    except ImportError:
        print('rocketride client not installed — run: .venv/bin/pip install rocketride', file=sys.stderr)
        return 1

    print(f'query: "{query}"')
    client = RocketRideClient()
    try:
        await client.connect()
        # A task outlives the client that started it, so the previous search is
        # very likely still running and use() would fail with "Pipeline is
        # already running". Clear it first.
        await stop_running(client, ROOT / args.pipe)
        result = await client.use(filepath=str(ROOT / args.pipe), pipelineTraceLevel=args.trace)
        token = result['token']

        question = Question()
        question.addQuestion(query)
        response = await client.chat(token=token, question=question)
    finally:
        await client.disconnect()

    if args.json:
        print(json.dumps(response, indent=2, default=str))
        return 0

    documents = response.get('documents') or []
    if not documents:
        print('\nno results — is the corpus ingested?')
        return 0

    print(f'\n{len(documents)} excerpt(s):')
    for index, doc in enumerate(documents, 1):
        show(index, doc if isinstance(doc, dict) else doc.toDict())
    return 0


if __name__ == '__main__':
    sys.exit(asyncio.run(main()))
