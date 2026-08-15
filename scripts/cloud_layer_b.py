#!/usr/bin/env python3
"""Run the Layer B retrieval leg on RocketRide Cloud.

This is the half of the hybrid search that Cloud can host. Layer B is
description similarity: embed the query with text-embedding-3-small, search
the classical-descriptions Pinecone index, return the matching sections. Every
component in it is a stock RocketRide node, which is the whole reason it can
run there -- Cloud has no mechanism to install the custom CLAP / RRF nodes.

It reads an index the local ingest already populated. Pinecone is a hosted
service, so the Cloud engine and the local engine are looking at the same
vectors; nothing is re-embedded and nothing is written.

Run:
  .venv/bin/python scripts/cloud_layer_b.py "a solo harpsichord playing something fast and baroque"
  .venv/bin/python scripts/cloud_layer_b.py --deploy      # register as a standing Cloud deployment
  .venv/bin/python scripts/cloud_layer_b.py --list        # what is deployed on Cloud
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLOUD_URI = 'https://api.rocketride.ai'
PIPELINE = ROOT / 'pipelines' / 'cloud_layer_b.pipe'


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
    """Expand ${ROCKETRIDE_*} before the spec leaves this machine.

    The engine expands these from its own environment, and the Cloud engine
    does not have our .env -- so the values have to be baked in here.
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


def spec():
    return substitute(json.loads(PIPELINE.read_text(encoding='utf-8')))


def documents_from(result):
    """Pull the documents lane out of whatever shape the response arrives in."""
    if result is None:
        return []
    if isinstance(result, (str, bytes)):
        try:
            result = json.loads(result)
        except (ValueError, TypeError):
            return []
    if isinstance(result, list):
        return result
    if isinstance(result, dict):
        for key in ('documents', 'data', 'result', 'objects'):
            inner = result.get(key)
            if isinstance(inner, list):
                return inner
            if isinstance(inner, dict):
                found = documents_from(inner)
                if found:
                    return found
    return []


def field(obj, *names, default=None):
    for name in names:
        if isinstance(obj, dict):
            if obj.get(name) is not None:
                return obj[name]
            meta = obj.get('metadata')
            if isinstance(meta, dict) and meta.get(name) is not None:
                return meta[name]
        else:
            value = getattr(obj, name, None)
            if value is not None:
                return value
            meta = getattr(obj, 'metadata', None)
            if meta is not None:
                value = getattr(meta, name, None)
                if value is not None:
                    return value
    return default


async def search(client, query, trace='summary'):
    """Ask the Cloud pipeline one question and return its Layer B documents.

    Same use()/chat() shape as scripts/search.py drives against the local
    engine -- the only difference is which engine the client is pointed at.
    """
    from rocketride.schema import Question

    # A task outlives the client that started it, so a previous run leaves one
    # alive on Cloud and use() then fails with "Pipeline is already running".
    # Clear it before asking for a new one.
    await stop_running(client)

    result = await client.use(pipeline=spec(), pipelineTraceLevel=trace)
    token = result['token'] if isinstance(result, dict) else result
    try:
        question = Question()
        question.addQuestion(query)
        response = await client.chat(token=token, question=question)
    finally:
        try:
            await client.terminate(token)
        except Exception:
            pass
    return documents_from(response)


async def stop_running(client):
    """Terminate any task already running for this pipeline's project."""
    resolved = spec()
    project_id = resolved.get('project_id')
    source = resolved.get('source')
    if not project_id or not source:
        return False
    try:
        token = await client.get_task_token(project_id, source)
    except Exception:
        return False
    if not token:
        return False
    try:
        await client.terminate(token)
        return True
    except Exception:
        return False


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('query', nargs='?')
    ap.add_argument('--deploy', action='store_true', help='register a standing Cloud deployment')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--stop', action='store_true', help='terminate a leftover running task')
    ap.add_argument('--json', action='store_true')
    args = ap.parse_args()

    load_env()
    apikey = os.environ.get('ROCKETRIDE_APIKEY', '').strip()
    if not apikey:
        print('ROCKETRIDE_APIKEY is not set in .env — Cloud needs it (onprem does not).', file=sys.stderr)
        return 2

    from rocketride import RocketRideClient

    client = RocketRideClient(uri=CLOUD_URI, auth=apikey)
    try:
        info = await client.connect()
        who = info.get('email') if isinstance(info, dict) else None
        print(f'cloud: {CLOUD_URI}  ({who or "connected"})\n')

        if args.stop:
            print('stopped a running task' if await stop_running(client) else 'nothing running')

        if args.deploy:
            try:
                result = await client.deploy.add(pipeline=spec())
                print('deployed to Cloud:')
                print('  ' + json.dumps(result, indent=2, default=str)[:600] + '\n')
            except RuntimeError as exc:
                if 'Invalid command' not in str(exc):
                    raise
                # The deploy API is an engine extension; Cloud does not answer
                # rrext_deploy_add. Nothing is lost -- the pipeline still runs
                # there on demand, which is how cloud_layer_b drives it -- but
                # it cannot be left resident the way the local one can.
                print('Cloud does not accept deployments (rrext_deploy_add is an on-prem command).')
                print('The pipeline still runs on Cloud per search; it just is not left resident.\n')

        if args.list:
            try:
                deployments = await client.deploy.list()
            except RuntimeError as exc:
                print(f'Cloud deployment listing unavailable: {exc}')
                deployments = None
            items = deployments if isinstance(deployments, list) else (deployments or {}).get('deployments', [])
            print(f'{len(items)} Cloud deployment(s):')
            for item in items:
                pipeline = item.get('pipeline') or {} if isinstance(item, dict) else {}
                print(f'  {pipeline.get("name") or item}')
                print(f'     project_id : {pipeline.get("project_id")}')
                for key in ('state', 'schedule'):
                    if isinstance(item, dict) and item.get(key) is not None:
                        print(f'     {key:11}: {item[key]}')

        if args.query:
            print(f'query: {args.query}\n')
            docs = await search(client, args.query)
            if args.json:
                print(json.dumps(docs, indent=2, default=str))
            else:
                print(f'{len(docs)} section(s) from Layer B (Cloud):')
                for i, doc in enumerate(docs, 1):
                    title = field(doc, 'track_title', 'title', 'name', default='(untitled)')
                    start = field(doc, 'start_seconds', 'start', default='?')
                    end = field(doc, 'end_seconds', 'end', default='?')
                    score = field(doc, 'score', '_score')
                    text = (field(doc, 'text', 'description', default='') or '')
                    text = ' '.join(str(text).split())[:150]
                    head = f'  {i:2}. {title}  [{start}s-{end}s]'
                    if score is not None:
                        head += f'  score={float(score):.4f}'
                    print(head)
                    if text:
                        print(f'      {text}')
    finally:
        try:
            await client.disconnect()
        except Exception:
            pass
    return 0


if __name__ == '__main__':
    sys.exit(asyncio.run(main()))
