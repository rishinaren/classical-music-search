#!/usr/bin/env python3
"""Static and behavioural checks over the local node set.

Catches, without standing up the engine, the failure modes that otherwise only
appear once a pipeline is running:

  - a services.json that does not parse (they are JSONC: comments and trailing
    commas are legal and must be stripped before json.loads)
  - a shape referencing a field that was never defined, which renders as an
    empty config form on the canvas
  - a missing or multicolour icon (multicolour SVGs skip theme tinting)
  - a lane wiring that cannot connect, which the canvas rejects as an invalid edge
  - the grouping and fusion logic, exercised on synthetic documents

Run:  .venv/bin/python scripts/validate_nodes.py
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jsonc  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
NODES = ROOT / 'local_nodes'

# The wiring the pipelines depend on: (producer, lane, consumer).
# Built-in providers are named by their PROTOCOL, which is what the engine
# registers -- nodes/store_pinecone/ declares "pinecone://" and is served as
# `pinecone`. Using the directory name here would not match a running engine.
BUILTIN_LANES = {
    'webhook': {'_source': ['tags', 'text', 'json', 'audio', 'video', 'image', 'questions']},
    'chat': {'_source': ['questions']},
    'pinecone': {'documents': [], 'questions': ['documents', 'answers', 'questions']},
    'embedding_openai': {'documents': ['documents'], 'questions': ['questions']},
    'llm_openai': {'questions': ['answers']},
}

EXPECTED_EDGES = [
    ('webhook', 'text', 'archive_audio'),
    ('archive_audio', 'audio', 'clap_embed'),
    ('clap_embed', 'documents', 'pinecone'),
    ('clap_embed', 'documents', 'section_group'),
    ('section_group', 'documents', 'describe_section'),
    ('describe_section', 'documents', 'embedding_openai'),
    ('embedding_openai', 'documents', 'pinecone'),
    ('chat', 'questions', 'query_rewrite'),
    ('query_rewrite', 'questions', 'clap_embed'),
    ('query_rewrite', 'questions', 'embedding_openai'),
    ('clap_embed', 'questions', 'pinecone'),
    ('embedding_openai', 'questions', 'pinecone'),
    ('pinecone', 'documents', 'fuse_rrf'),
    ('pinecone', 'questions', 'fuse_rrf'),
]

failures = []


def fail(msg):
    failures.append(msg)
    print(f'  FAIL  {msg}')


def load_jsonc(path: Path):
    # services.json is JSONC with BOTH full-line and trailing comments; a
    # string-aware scanner is required so URLs in values survive.
    return jsonc.load(path)


def check_nodes():
    print('== node manifests ==')
    manifests = {}
    candidates = sorted(
        p for p in NODES.iterdir()
        if p.is_dir() and not p.name.startswith(('.', '_'))
    )
    for node_dir in candidates:
        name = node_dir.name
        services = node_dir / 'services.json'
        if not services.exists():
            fail(f'{name}: no services.json')
            continue
        try:
            spec = load_jsonc(services)
        except json.JSONDecodeError as exc:
            fail(f'{name}: services.json does not parse — {exc}')
            continue

        manifests[name] = spec

        # 'preconfig' is required in practice even though the manifest comments
        # call it optional: without it the engine refuses the pipeline at load
        # with "<service> does not have a preconfig section". A node with no
        # model variants still needs a single "default" profile.
        for key in ('title', 'protocol', 'classType', 'register', 'node', 'path', 'prefix', 'lanes', 'preconfig'):
            if key not in spec:
                fail(f'{name}: missing required key "{key}"')

        preconfig = spec.get('preconfig') or {}
        profiles = preconfig.get('profiles') or {}
        if preconfig and preconfig.get('default') not in profiles:
            fail(f'{name}: preconfig.default "{preconfig.get("default")}" is not among {sorted(profiles)}')

        expected_path = f'local_nodes.{name}'
        if spec.get('path') != expected_path:
            fail(f'{name}: path is "{spec.get("path")}", expected "{expected_path}"')

        fields = set(spec.get('fields', {}))
        for section in spec.get('shape', []):
            for prop in section.get('properties', []):
                if prop not in fields:
                    fail(f'{name}: shape references undefined field "{prop}"')

        icon = spec.get('icon')
        if not icon:
            fail(f'{name}: no icon declared')
        elif not (node_dir / icon).exists():
            fail(f'{name}: icon "{icon}" not on disk')
        else:
            colors = set(re.findall(r'(?:fill|stroke)="(#[0-9a-fA-F]{3,6})"', (node_dir / icon).read_text()))
            if len(colors) > 1:
                fail(f'{name}: icon has {len(colors)} colours, so it will not theme-tint')

        for required in ('__init__.py', 'IGlobal.py', 'IInstance.py', 'requirements.txt'):
            if not (node_dir / required).exists():
                fail(f'{name}: missing {required}')

        lanes = spec.get('lanes', {})
        print(f'  ok    {name:16} lanes={json.dumps(lanes)}')
    return manifests


def check_wiring(manifests):
    print('\n== lane wiring ==')
    all_lanes = dict(BUILTIN_LANES)
    for name, spec in manifests.items():
        all_lanes[name] = spec['lanes']

    for producer, lane, consumer in EXPECTED_EDGES:
        p_lanes = all_lanes.get(producer)
        c_lanes = all_lanes.get(consumer)
        if p_lanes is None:
            fail(f'{producer} -> {consumer}: unknown producer')
            continue
        if c_lanes is None:
            fail(f'{producer} -> {consumer}: unknown consumer')
            continue
        produced = {out for outs in p_lanes.values() for out in outs}
        if lane not in produced:
            fail(f'{producer} does not produce "{lane}" (produces {sorted(produced)})')
            continue
        if lane not in c_lanes:
            fail(f'{consumer} does not accept "{lane}" (accepts {sorted(c_lanes)})')
            continue
        print(f'  ok    {producer} --{lane}--> {consumer}')


def check_logic():
    """Exercise section_group and fuse_rrf on synthetic documents."""
    print('\n== node logic ==')
    sys.path.insert(0, str(ROOT / 'scripts'))
    from node_harness import load_node_instance, make_chunk, make_hit  # noqa: E402

    # --- section_group: three distinct passages should become three sections --
    inst, sink = load_node_instance(
        'section_group',
        {'similarity_threshold': 0.88, 'min_section_seconds': 20, 'max_section_seconds': 90, 'max_labels': 3},
    )
    inst.open(None)
    chunks = []
    # 6 chunks of solo cello, then 6 of full orchestra, then 6 of solo cello again
    for i in range(18):
        block = i // 6
        label = ['solo cello', 'full symphony orchestra', 'solo cello'][block]
        base = [1.0, 0.0, 0.0] if block != 1 else [0.0, 1.0, 0.0]
        chunks.append(make_chunk(start=i * 5.0, label=label, base=base))
    inst.writeDocuments(chunks)
    inst.close()
    sections = sink.documents
    print(f'  section_group: 18 chunks -> {len(sections)} sections')
    if len(sections) != 3:
        fail(f'section_group produced {len(sections)} sections, expected 3')
    else:
        for s in sections:
            print(f'      {s.metadata.start_sec:6.0f}s-{s.metadata.end_sec:6.0f}s  '
                  f'{getattr(s.metadata, "facet_instrumentation", None)}  chunks={s.metadata.chunk_count}')
        if any(s.embedding for s in sections):
            fail('section_group emitted an embedding; index B expects the text embedder to set it')

    # --- fuse_rrf: two layers, overlapping hits, 20s window -------------------
    inst, sink = load_node_instance(
        'fuse_rrf',
        {'rrf_k': 60, 'limit': 10, 'clip_seconds': 20, 'merge_gap_seconds': 2, 'audio_model_hint': 'clap'},
    )
    inst.open(None)
    inst.writeDocuments([
        make_hit('https://a/1.mp3', 100.0, 110.0, 0.91, 'laion/larger_clap_music_and_speech'),
        make_hit('https://a/1.mp3', 105.0, 115.0, 0.89, 'laion/larger_clap_music_and_speech'),
        make_hit('https://a/2.mp3', 30.0, 40.0, 0.80, 'laion/larger_clap_music_and_speech'),
    ])
    inst.writeDocuments([
        make_hit('https://a/2.mp3', 20.0, 95.0, 0.77, 'text-embedding-3-small', section=True),
        make_hit('https://a/3.mp3', 5.0, 60.0, 0.72, 'text-embedding-3-small', section=True),
    ])
    inst.writeQuestions(object())
    clips = sink.documents
    print(f'  fuse_rrf: 5 hits across 2 layers -> {len(clips)} clips')
    for c in clips:
        span = c.metadata.clip_end_sec - c.metadata.clip_start_sec
        print(f'      score={c.score:.5f}  layers={c.metadata.matched_layers}  '
              f'clip={c.metadata.clip_start_sec:.1f}-{c.metadata.clip_end_sec:.1f}s ({span:.0f}s)')
        if abs(span - 20.0) > 0.01:
            fail(f'fuse_rrf produced a {span:.1f}s clip, expected exactly 20s')

    # The two overlapping chunk hits on 1.mp3 must collapse to one result.
    sources = [c.metadata.source_url for c in clips]
    if sources.count('https://a/1.mp3') != 1:
        fail(f'fuse_rrf returned {sources.count("https://a/1.mp3")} results for one overlapping passage, expected 1')
    else:
        print('      overlapping chunk hits correctly merged into one clip')

    # 2.mp3 was found by BOTH layers, so it should outrank single-layer hits.
    top = clips[0]
    if len(top.metadata.matched_layers) < 2:
        fail(f'fuse_rrf top result matched only {top.metadata.matched_layers}; '
             'a document found by both layers should rank first')
    else:
        print(f'      cross-layer agreement ranked first: {top.metadata.matched_layers}')


def main():
    manifests = check_nodes()
    check_wiring(manifests)
    check_logic()
    print()
    if failures:
        print(f'{len(failures)} check(s) FAILED')
        return 1
    print('all checks passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
