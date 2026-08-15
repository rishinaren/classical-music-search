#!/usr/bin/env python3
"""Export the real chat transcript from Claude Code's session JSONL.

Claude Code records every session under
~/.claude/projects/<slug>/<session-id>.jsonl, one JSON object per line. This
pulls the actual conversation out of those files verbatim rather than
reconstructing it from memory.

What it takes:
  - assistant records -> the `text` content blocks (what was said in chat)
  - user records      -> only genuine human input

What it drops, and why:
  - tool_use / tool_result blocks: these are the mechanics (commands run, files
    read), not what was said. The point of this file is the conversation.
  - thinking blocks: internal reasoning, never shown in chat.
  - isSidechain records: subagent conversations, not this chat.
  - system-reminder / caveat wrappers and attachment payloads injected into
    user turns by the harness: not typed by the human.

Several session files are forks or resumes of one another and overlap heavily,
so records are de-duplicated by uuid, then by exact text, and sorted by
timestamp.

Run:
  .venv/bin/python scripts/export_transcript.py
  .venv/bin/python scripts/export_transcript.py --out TRANSCRIPT.txt --assistant-only
"""

import argparse
import glob
import json
import os
import re
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SESSIONS = os.path.expanduser('~/.claude/projects/-Users-rishi-Desktop-RR-project')

# Harness-injected wrappers that appear inside user turns but were not typed by
# the human. Stripped so the transcript reads as the actual conversation.
NOISE_PATTERNS = [
    re.compile(r'<system-reminder>.*?</system-reminder>', re.S),
    re.compile(r'<command-name>.*?</command-message>', re.S),
    re.compile(r'<local-command-stdout>.*?</local-command-stdout>', re.S),
    re.compile(r'<task-notification>.*?</task-notification>', re.S),
    re.compile(r'Caveat: The messages below were generated .*?$', re.M),
]

# A user turn that is only one of these is harness plumbing, not human speech.
SKIP_IF_STARTS = (
    '[SYSTEM NOTIFICATION',
    'The user sent a new message while you were working',
    'Tool loaded.',
    'No response requested.',
)


def clean(text: str) -> str:
    for pattern in NOISE_PATTERNS:
        text = pattern.sub('', text)
    return text.strip()


def text_blocks(content) -> str:
    """Concatenate only the human-visible text blocks of a message."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ''
    parts = []
    for block in content:
        if isinstance(block, dict) and block.get('type') == 'text':
            parts.append(block.get('text') or '')
    return '\n'.join(p for p in parts if p)


def collect(session_dir: str):
    records = []
    seen_uuid, seen_text = set(), set()

    for path in sorted(glob.glob(os.path.join(session_dir, '*.jsonl'))):
        with open(path, 'r', encoding='utf-8', errors='replace') as handle:
            for line in handle:
                try:
                    obj = json.loads(line)
                except Exception:
                    continue

                if obj.get('isSidechain'):
                    continue
                kind = obj.get('type')
                if kind not in ('user', 'assistant'):
                    continue

                message = obj.get('message')
                if not isinstance(message, dict):
                    continue
                role = message.get('role')
                if role not in ('user', 'assistant'):
                    continue

                body = clean(text_blocks(message.get('content')))
                if not body:
                    continue
                if role == 'user' and body.startswith(SKIP_IF_STARTS):
                    continue

                uuid = obj.get('uuid')
                if uuid and uuid in seen_uuid:
                    continue
                key = (role, body)
                if key in seen_text:
                    continue
                if uuid:
                    seen_uuid.add(uuid)
                seen_text.add(key)

                records.append({
                    'role': role,
                    'text': body,
                    'timestamp': obj.get('timestamp') or '',
                    'session': obj.get('sessionId', '')[:8],
                })

    records.sort(key=lambda r: r['timestamp'])
    return records


def stamp(iso: str) -> str:
    if not iso:
        return '??:??'
    try:
        return datetime.fromisoformat(iso.replace('Z', '+00:00')).astimezone().strftime('%m-%d %H:%M')
    except Exception:
        return iso[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sessions', default=DEFAULT_SESSIONS)
    ap.add_argument('--out', default='TRANSCRIPT.txt')
    ap.add_argument('--assistant-only', action='store_true',
                    help='omit the human turns, keeping only what Claude said')
    args = ap.parse_args()

    records = collect(args.sessions)
    if args.assistant_only:
        records = [r for r in records if r['role'] == 'assistant']

    assistants = sum(1 for r in records if r['role'] == 'assistant')
    users = sum(1 for r in records if r['role'] == 'user')
    words = sum(len(r['text'].split()) for r in records if r['role'] == 'assistant')

    out = ROOT / args.out
    with out.open('w', encoding='utf-8') as handle:
        handle.write('=' * 80 + '\n')
        handle.write('CLASSICAL MUSIC SEARCH — FULL CHAT TRANSCRIPT\n')
        handle.write('=' * 80 + '\n\n')
        handle.write('Verbatim, extracted from Claude Code session JSONL at\n')
        handle.write(f'  {args.sessions}\n\n')
        handle.write('Every message exactly as written in chat, in chronological order,\n')
        handle.write('de-duplicated across forked/resumed sessions. Tool calls, file contents\n')
        handle.write('and internal reasoning are excluded — this is the conversation itself.\n\n')
        handle.write(f'  assistant messages : {assistants}\n')
        handle.write(f'  human messages     : {users}\n')
        handle.write(f'  words written by Claude : {words:,}\n')
        if records:
            handle.write(f'  span               : {stamp(records[0]["timestamp"])}'
                         f' -> {stamp(records[-1]["timestamp"])}\n')
        handle.write('\n' + '=' * 80 + '\n\n')

        for record in records:
            who = 'CLAUDE' if record['role'] == 'assistant' else 'RISHI'
            handle.write(f'\n{"-" * 80}\n[{stamp(record["timestamp"])}]  {who}\n{"-" * 80}\n\n')
            handle.write(record['text'].rstrip() + '\n')

    print(f'wrote {out}')
    print(f'  {assistants} assistant messages, {users} human messages, {words:,} words from Claude')
    if records:
        print(f'  span {stamp(records[0]["timestamp"])} -> {stamp(records[-1]["timestamp"])}')


if __name__ == '__main__':
    main()
