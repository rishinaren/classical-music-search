#!/usr/bin/env python3
"""Check the .pipe files against the real node manifests.

Built-in lane definitions are read from the engine repo rather than hardcoded,
so this stays honest if the engine changes underneath us.

Checks performed:
  - the .pipe parses and project_id is a literal GUID (variables are rejected there)
  - the declared source exists and is a source component
  - every provider resolves to a real node
  - every input edge is lane-valid in both directions
  - control connections sit on the CONTROLLED node and satisfy its invoke rules
  - every ${ROCKETRIDE_*} referenced is defined in .env, and no non-ROCKETRIDE
    variable is used
  - every component carries ui.position, without which the canvas stacks
    everything at the origin

Run:  .venv/bin/python scripts/validate_pipelines.py
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jsonc  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ENGINE_NODES = ROOT.parent / 'rocketride-server' / 'nodes' / 'src' / 'nodes'
LOCAL_NODES = ROOT / 'local_nodes'

GUID = re.compile(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$', re.I)
VAR = re.compile(r'\$\{([A-Za-z_][A-Za-z0-9_]*)\}')

failures = []


def fail(msg):
    failures.append(msg)
    print(f'  FAIL  {msg}')


def load_jsonc(path: Path):
    # services.json is JSONC with BOTH full-line and trailing comments; a
    # string-aware scanner is required so URLs in values survive.
    return jsonc.load(path)


def catalog_from_engine():
    """Ask the running engine what it actually serves.

    This is the only fully authoritative source. The directory a node lives in
    is NOT its provider name -- nodes/store_pinecone/ declares "pinecone://"
    and the engine registers it as `pinecone`. An earlier version of this
    script accepted both spellings, which let `store_pinecone` pass validation
    and then fail at runtime with "The service store_pinecone was not found".
    """
    import urllib.request

    uri = None
    env = ROOT / '.env'
    if env.exists():
        for line in env.read_text(encoding='utf-8').splitlines():
            if line.strip().startswith('ROCKETRIDE_URI='):
                uri = line.split('=', 1)[1].strip()
    if not uri:
        return None

    try:
        with urllib.request.urlopen(f'{uri.rstrip("/")}/services', timeout=10) as response:
            data = json.load(response)
    except Exception:
        return None

    found = []

    def walk(node):
        if isinstance(node, dict):
            if isinstance(node.get('protocol'), str):
                found.append(node)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(data)
    return {
        spec['protocol'].replace('://', ''): {
            'lanes': spec.get('lanes', {}),
            'invoke': spec.get('invoke', {}),
            'classType': spec.get('classType', []),
        }
        for spec in found
    }


def catalog_from_disk():
    """Fallback when no engine is running. Keyed on protocol ONLY."""
    catalog = {}
    for base in (ENGINE_NODES, LOCAL_NODES):
        if not base.exists():
            continue
        for node_dir in base.iterdir():
            if not node_dir.is_dir() or node_dir.name.startswith(('.', '_')):
                continue
            for services in sorted(node_dir.glob('services*.json')):
                try:
                    spec = load_jsonc(services)
                except Exception:
                    continue
                protocol = (spec.get('protocol') or '').replace('://', '')
                if protocol:
                    catalog[protocol] = {
                        'lanes': spec.get('lanes', {}),
                        'invoke': spec.get('invoke', {}),
                        'classType': spec.get('classType', []),
                    }
    return catalog


def build_catalog():
    live = catalog_from_engine()
    if live:
        print(f'catalog: {len(live)} providers (live engine)')
        return live
    disk = catalog_from_disk()
    print(f'catalog: {len(disk)} providers (from disk — engine not reachable)')
    return disk


def env_names():
    env = ROOT / '.env'
    if not env.exists():
        return set()
    names = set()
    for line in env.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if line and not line.startswith('#') and '=' in line:
            names.add(line.split('=', 1)[0].strip())
    return names


def collect_vars(value):
    if isinstance(value, str):
        return set(VAR.findall(value))
    if isinstance(value, dict):
        return set().union(*(collect_vars(v) for v in value.values())) if value else set()
    if isinstance(value, list):
        return set().union(*(collect_vars(v) for v in value)) if value else set()
    return set()


def check_pipe(path: Path, catalog, defined_env):
    print(f'\n== {path.name} ==')
    spec = json.loads(path.read_text(encoding='utf-8'))

    project_id = spec.get('project_id', '')
    if not GUID.match(project_id):
        fail(f'{path.name}: project_id must be a literal GUID, got "{project_id}"')

    components = {c['id']: c for c in spec.get('components', [])}
    if not components:
        fail(f'{path.name}: no components')
        return

    source = spec.get('source')
    if source not in components:
        fail(f'{path.name}: source "{source}" is not a component')
    else:
        src_provider = components[source]['provider']
        src_lanes = catalog.get(src_provider, {}).get('lanes', {})
        if '_source' not in src_lanes:
            fail(f'{path.name}: source "{source}" ({src_provider}) is not a source component')

    # providers resolve
    for cid, comp in components.items():
        if comp['provider'] not in catalog:
            fail(f'{path.name}: unknown provider "{comp["provider"]}" on {cid}')

    # lane edges
    for cid, comp in components.items():
        consumer = catalog.get(comp['provider'])
        if consumer is None:
            continue
        for edge in comp.get('input', []):
            lane, origin = edge['lane'], edge['from']
            if origin not in components:
                fail(f'{path.name}: {cid} inputs from unknown component "{origin}"')
                continue
            producer = catalog.get(components[origin]['provider'])
            if producer is None:
                continue
            produced = {out for outs in producer['lanes'].values() for out in outs}
            if lane not in produced:
                fail(f'{path.name}: {origin} ({components[origin]["provider"]}) does not produce "{lane}"')
            elif lane not in consumer['lanes']:
                fail(f'{path.name}: {cid} ({comp["provider"]}) does not accept "{lane}"')
            else:
                print(f'  ok    {origin} --{lane}--> {cid}')

    # control connections
    satisfied = {}
    for cid, comp in components.items():
        for ctrl in comp.get('control', []):
            target, class_type = ctrl.get('from'), ctrl.get('classType')
            if target not in components:
                fail(f'{path.name}: {cid} declares control from unknown "{target}"')
                continue
            requirement = catalog.get(components[target]['provider'], {}).get('invoke', {})
            if class_type not in requirement:
                fail(f'{path.name}: {components[target]["provider"]} does not require a "{class_type}"')
                continue
            satisfied.setdefault((target, class_type), 0)
            satisfied[(target, class_type)] += 1
            print(f'  ok    {cid} --control:{class_type}--> {target}')

    for cid, comp in components.items():
        for class_type, rule in catalog.get(comp['provider'], {}).get('invoke', {}).items():
            count = satisfied.get((cid, class_type), 0)
            low, high = rule.get('min', 0), rule.get('max')
            if count < low:
                fail(f'{path.name}: {cid} needs at least {low} "{class_type}" control connection(s), has {count}')
            if high is not None and count > high:
                fail(f'{path.name}: {cid} allows at most {high} "{class_type}", has {count}')

    # env vars + canvas layout
    used = collect_vars(spec)
    for name in sorted(used):
        if not name.startswith('ROCKETRIDE_'):
            fail(f'{path.name}: "{name}" must be prefixed ROCKETRIDE_ to reach pipeline tasks')
        elif name not in defined_env:
            fail(f'{path.name}: ${{{name}}} is not defined in .env')
    print(f'  ok    {len(used)} environment variable(s) resolved')

    missing_ui = [cid for cid, c in components.items() if not c.get('ui', {}).get('position')]
    if missing_ui:
        fail(f'{path.name}: missing ui.position on {missing_ui} — the canvas would stack them')
    else:
        print(f'  ok    all {len(components)} components have canvas positions')


def main():
    catalog = build_catalog()
    defined = env_names()
    for pipe in sorted((ROOT / 'pipelines').glob('*.pipe')):
        check_pipe(pipe, catalog, defined)
    print()
    if failures:
        print(f'{len(failures)} check(s) FAILED')
        return 1
    print('all pipeline checks passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
