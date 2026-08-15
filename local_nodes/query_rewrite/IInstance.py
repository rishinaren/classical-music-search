# =============================================================================
# Per-object lane handling for the query rewriting node.
# =============================================================================

from rocketlib import Entry, IInstanceBase, debug, warning
from rocketlib.types import IInvokeLLM
from ai.common.schema import Question, QuestionType

from .IGlobal import IGlobal


class IInstance(IInstanceBase):
    """Rewrites a vague listener request into terms CLAP can actually hear.

    questions -> questions. This sits BEFORE both retrieval layers, so one
    rewrite improves the audio search and the description search at once.

    Why it is needed: CLAP was trained on audio-caption pairs, so it responds to
    concrete acoustic description ('a solo cello playing slowly, unaccompanied')
    and not to affect alone ('something for a rainy day'). Real users type the
    latter. Without this step the query vector lands nowhere near the audio
    vectors and Layer A returns noise.

    The rewrite is steered toward the same vocabulary used to label the chunks,
    because a query phrased in the label vocabulary is closest to what the
    corpus was actually scored against.
    """

    IGlobal: IGlobal

    def open(self, obj: Entry):
        pass

    def writeQuestions(self, question):
        if not question.questions:
            return

        for q in question.questions:
            original = (q.text or '').strip()
            if not original:
                continue
            try:
                rewritten = self._rewrite(original)
            except Exception as exc:
                # A failed rewrite must not fail the search. Falling through
                # with the original text gives a worse result, not no result.
                warning(f'query_rewrite: falling back to the original query: {exc}')
                continue

            if not rewritten:
                continue

            q.text = rewritten
            # The original is logged, NOT stashed on the question object:
            # QuestionText is a pydantic model without extra='allow', so
            # assigning an undeclared attribute raises
            # '"QuestionText" object has no field "original_text"' and kills
            # the search before it reaches either store.
            debug(f'    query_rewrite: "{original[:60]}" -> "{rewritten[:60]}"')

    def _rewrite(self, text: str) -> str:
        question = Question(
            type=QuestionType.QUESTION,
            role=(
                'You are a musicologist who translates vague listener requests into concrete '
                'acoustic descriptions that an audio-text embedding model can match against '
                'recordings of classical music.'
            ),
        )

        # addInstruction takes (title, instruction) -- two arguments, not one.
        question.addInstruction(
            'Task',
            'Rewrite the request as a single sentence describing what the music SOUNDS like. '
            'Name the instruments you would expect to hear, the texture, the tempo and the '
            'character. Describe only audible qualities.',
        )
        question.addInstruction(
            'Avoid unhearable terms',
            'Do not name composers, works, opus numbers, historical periods or music theory '
            'terms such as fugue, sonata form or cadence. An embedding model trained on audio '
            'captions cannot hear any of those; they add noise to the query.',
        )
        question.addInstruction(
            'Controlled vocabulary',
            'Prefer wording from this controlled vocabulary where it fits naturally: '
            + self.IGlobal.vocabulary_hint,
        )
        question.addInstruction(
            'Output format', 'Reply with the rewritten sentence only, no preamble and no quotation marks.'
        )
        question.addQuestion(text)

        result = self.instance.invoke(IInvokeLLM.Ask(question=question))
        answer = (result.getText() or '').strip()

        # Models occasionally wrap the sentence in quotes despite instruction.
        if len(answer) > 1 and answer[0] == answer[-1] and answer[0] in '"\'':
            answer = answer[1:-1].strip()
        return answer

    def close(self):
        pass
