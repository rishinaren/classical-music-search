#!/usr/bin/env python3
"""Run a search with the event stream attached and print what the nodes say.

The engine's own stdout carries only the web server's access log; a node's
debug()/warning() output and the per-component flow trace are delivered as DAP
events over the client websocket instead. Without subscribing to them a node
that swallows its own failure -- which cloud_layer_b does by design -- looks
identical to a node that simply found nothing.

Run:
  .venv/bin/python scripts/trace_search.py "a fast harpsichord dance"
  .venv/bin/python scripts/trace_search.py --pipe pipelines/query.pipe "..."
  .venv/bin/python scripts/trace_search.py --filter cloud "..."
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


def flatten(value, limit=400):
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    text = ' '.join(text.split())
    return text[:limit]


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('query', nargs='+')
    ap.add_argument('--pipe', default='pipelines/query_hybrid.pipe')
    ap.add_argument('--filter', default=None, help='only print events containing this substring')
    ap.add_argument('--events', default='ALL')
    args = ap.parse_args()

    load_env()
    query = ' '.join(args.query)

    from rocketride import RocketRideClient
    from rocketride.schema import Question

    seen = []

    class Traced(RocketRideClient):
        async def on_event(self, message):
            seen.append(message)
            body = message.get('body', message) if isinstance(message, dict) else message
            text = flatten(body, 100000)
            if args.filter and args.filter.lower() not in text.lower():
                return
            name = message.get('event') if isinstance(message, dict) else '?'
            print(f'  [{name}] {text[:400]}')

    client = Traced()
    spec = json.loads((ROOT / args.pipe).read_text(encoding='utf-8'))
    try:
        await client.connect()

        # Clear a task left running by an earlier search.
        if spec.get('project_id') and spec.get('source'):
            try:
                stale = await client.get_task_token(spec['project_id'], spec['source'])
                if stale:
                    await client.terminate(stale)
            except Exception:
                pass

        result = await client.use(filepath=str(ROOT / args.pipe), pipelineTraceLevel='full')
        token = result['token']
        await client.set_events(token, [args.events])

        question = Question()
        question.addQuestion(query)
        response = await client.chat(token=token, question=question)

        documents = response.get('documents') or []
        print(f'\n{len(documents)} result(s)')
        for doc in documents:
            meta = doc.get('metadata', {}) if isinstance(doc, dict) else {}
            print(f'  {meta.get("track_title")}  matched={meta.get("matched_layers")}')
    finally:
        await client.disconnect()

    print(f'\n{len(seen)} event(s) received')
    return 0


if __name__ == '__main__':
    sys.exit(asyncio.run(main()))
