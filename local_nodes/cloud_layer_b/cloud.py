# =============================================================================
# A thin, synchronous handle on a pipeline running on RocketRide Cloud.
# =============================================================================

import asyncio
import json
import os
import re
import threading
from typing import Any, Dict, List, Optional, Set

DEFAULT_CLOUD_URI = 'https://api.rocketride.ai'

PLACEHOLDER = re.compile(r'\$\{(ROCKETRIDE_[A-Z0-9_]+)\}')


def resolve_variable(name: str) -> Optional[str]:
    """Find one ROCKETRIDE_* value from inside a running node.

    This is not simply os.environ. A .pipe's ${ROCKETRIDE_*} placeholders are
    expanded by the engine from the env dict the client forwarded with the
    execute request -- per task, not per process -- so a node's own os.environ
    is usually empty of them. rocketlib.expand reaches that task environment,
    using %NAME% rather than ${NAME}.

    Getting this wrong is quiet and expensive: the unresolved literal
    '${ROCKETRIDE_PINECONE_KEY}' travels to Cloud perfectly happily and comes
    back as a 401 from Pinecone, which reads as a credentials problem rather
    than a substitution one.
    """
    value = os.environ.get(name)
    if value:
        return value
    try:
        from rocketlib import expand

        resolved = expand(f'%{name}%')
    except Exception:
        return None
    if resolved and resolved != f'%{name}%':
        return resolved
    return None


def unresolved_names(value: Any) -> Set[str]:
    """Placeholders still present after substitution, for a useful error."""
    if isinstance(value, str):
        return set(PLACEHOLDER.findall(value))
    if isinstance(value, dict):
        return set().union(*(unresolved_names(v) for v in value.values())) if value else set()
    if isinstance(value, list):
        return set().union(*(unresolved_names(v) for v in value)) if value else set()
    return set()


def substitute_env(value: Any, extra: Optional[Dict[str, str]] = None) -> Any:
    """Expand ${ROCKETRIDE_*} before the spec leaves this machine.

    The Cloud engine has no access to this machine's environment, so every
    placeholder has to be replaced with a literal value here.
    """
    if isinstance(value, str):

        def replace(match):
            name = match.group(1)
            if extra and extra.get(name):
                return extra[name]
            return resolve_variable(name) or match.group(0)

        return PLACEHOLDER.sub(replace, value)
    if isinstance(value, dict):
        return {k: substitute_env(v, extra) for k, v in value.items()}
    if isinstance(value, list):
        return [substitute_env(v, extra) for v in value]
    return value


def documents_from(response: Any) -> List[Dict]:
    """Dig the documents lane out of whatever shape the response arrives in."""
    if response is None:
        return []
    if isinstance(response, (str, bytes)):
        try:
            response = json.loads(response)
        except (ValueError, TypeError):
            return []
    if isinstance(response, list):
        return [d for d in response if isinstance(d, dict)]
    if isinstance(response, dict):
        for key in ('documents', 'data', 'result', 'objects'):
            inner = response.get(key)
            if isinstance(inner, list):
                return [d for d in inner if isinstance(d, dict)]
            if isinstance(inner, dict):
                found = documents_from(inner)
                if found:
                    return found
    return []


class CloudSession:
    """Keeps one Cloud pipeline task alive and asks it questions.

    The RocketRide client is asyncio and websocket-based, but a node's lane
    callbacks are plain synchronous calls. Rather than spin an event loop per
    question -- which would also mean a fresh Cloud task each time, and booting
    one costs about ten seconds -- this owns a private thread running a single
    loop, connects once, and reuses the same task for every search.
    """

    def __init__(self, uri: str, apikey: str, spec: Dict, trace: str = 'none', timeout: float = 120.0):
        self.uri = uri or DEFAULT_CLOUD_URI
        self.apikey = apikey
        self.spec = spec
        self.trace = trace
        self.timeout = timeout

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._client = None
        self._token: Optional[str] = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------- lifecycle

    def _ensure_loop(self):
        if self._loop is not None:
            return
        ready = threading.Event()

        def run():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            ready.set()
            loop.run_forever()

        self._thread = threading.Thread(target=run, name='cloud-layer-b', daemon=True)
        self._thread.start()
        ready.wait(timeout=10)

    def _run(self, coro, timeout: Optional[float] = None):
        self._ensure_loop()
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result(timeout=timeout or self.timeout)

    def connect(self):
        """Connect and start the Cloud task. Safe to call repeatedly."""
        with self._lock:
            if self._token:
                return self._token
            self._run(self._connect())
            return self._token

    async def _connect(self):
        from rocketride import RocketRideClient

        if self._client is None:
            self._client = RocketRideClient(uri=self.uri, auth=self.apikey)
            await self._client.connect()

        # A task outlives the client that started it, so a task left running by
        # an earlier engine process makes use() fail with "Pipeline is already
        # running". Clear it rather than giving up.
        await self._terminate_existing()

        result = await self._client.use(pipeline=self.spec, pipelineTraceLevel=self.trace)
        self._token = result['token'] if isinstance(result, dict) else result

    async def _terminate_existing(self):
        project_id = self.spec.get('project_id')
        source = self.spec.get('source')
        if not project_id or not source:
            return
        try:
            # get_task_token takes (project_id, source) -- two arguments.
            token = await self._client.get_task_token(project_id, source)
        except Exception:
            return
        if token:
            try:
                await self._client.terminate(token)
            except Exception:
                pass

    # ----------------------------------------------------------------- query

    def ask(self, text: str) -> List[Dict]:
        """Send one question to the Cloud pipeline and return its documents."""
        with self._lock:
            if not self._token:
                self._run(self._connect())
            try:
                return self._run(self._ask(text))
            except Exception:
                # A dropped websocket or an expired task shows up here. Rebuild
                # the session once before giving up, so a long-lived engine is
                # not permanently degraded by one transient failure.
                self._reset()
                self._run(self._connect())
                return self._run(self._ask(text))

    async def _ask(self, text: str) -> List[Dict]:
        from rocketride.schema import Question

        question = Question()
        question.addQuestion(text)
        response = await self._client.chat(token=self._token, question=question)
        return documents_from(response)

    def _reset(self):
        self._token = None
        client, self._client = self._client, None
        if client is not None:
            try:
                self._run(client.disconnect(), timeout=15)
            except Exception:
                pass

    # -------------------------------------------------------------- shutdown

    def close(self):
        with self._lock:
            if self._client is not None:
                try:
                    if self._token:
                        self._run(self._client.terminate(self._token), timeout=20)
                except Exception:
                    pass
                try:
                    self._run(self._client.disconnect(), timeout=20)
                except Exception:
                    pass
            self._client = None
            self._token = None
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._loop = None
