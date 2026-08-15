"""Parse the JSONC that RocketRide uses for services.json.

Node manifests are JSON with comments and trailing commas. Both forms of
comment appear in the engine's own manifests:

    "title": "Transformer",          // full-line comments above keys
    "modelTotalTokens": 1050000,     // and trailing comments after values

A regex cannot do this safely. Stripping `//` to end-of-line anywhere would
destroy the `"documentation": "https://docs.rocketride.org"` value that nearly
every manifest carries, and stripping only full-line comments leaves the
trailing ones behind. So the scanner tracks whether it is inside a string.
"""

import json


def strip(text: str) -> str:
    """Remove // and /* */ comments and trailing commas, respecting strings."""
    out = []
    in_string = False
    quote = ''
    escaped = False
    i = 0
    length = len(text)

    while i < length:
        char = text[i]

        if in_string:
            out.append(char)
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == quote:
                in_string = False
            i += 1
            continue

        if char in '"\'':
            in_string = True
            quote = char
            out.append(char)
            i += 1
            continue

        if char == '/' and i + 1 < length:
            nxt = text[i + 1]
            if nxt == '/':
                while i < length and text[i] != '\n':
                    i += 1
                continue
            if nxt == '*':
                i += 2
                while i + 1 < length and not (text[i] == '*' and text[i + 1] == '/'):
                    i += 1
                i += 2
                continue

        out.append(char)
        i += 1

    cleaned = ''.join(out)

    # Trailing commas, also string-aware: a comma inside a value such as
    # "Lower case, alphanumeric" must survive.
    result = []
    in_string = False
    quote = ''
    escaped = False
    for index, char in enumerate(cleaned):
        if in_string:
            result.append(char)
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == quote:
                in_string = False
            continue
        if char in '"\'':
            in_string = True
            quote = char
            result.append(char)
            continue
        if char == ',':
            rest = cleaned[index + 1 :]
            stripped = rest.lstrip()
            if stripped[:1] in ('}', ']'):
                continue  # drop the trailing comma
        result.append(char)

    return ''.join(result)


def load(path) -> dict:
    return json.loads(strip(path.read_text(encoding='utf-8')))
