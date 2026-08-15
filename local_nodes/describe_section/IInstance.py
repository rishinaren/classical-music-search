# =============================================================================
# Per-object lane handling for the section description node.
# =============================================================================

from typing import List

from rocketlib import Entry, IInstanceBase, debug, monitorStatus, warning
from rocketlib.types import IInvokeLLM
from ai.common.schema import Doc, Question, QuestionType

from .IGlobal import IGlobal


class IInstance(IInstanceBase):
    """Writes a short prose description for each audio section.

    documents -> documents. Rewrites page_content from a facet label dump into
    a sentence a person would actually search for, then hands it to a text
    embedder for index B.

    The important constraint, and the reason the prompt is written the way it
    is: THIS MODEL NEVER HEARS THE AUDIO. Its entire input is the section
    summary built upstream -- bibliographic facts from the archive plus facet
    labels inferred by CLAP. So the prompt separates the two and tells the model
    to treat the labels as uncertain. Without that, it writes confident prose
    about music it has no access to, and Layer B fills with plausible fiction
    that retrieves well and is wrong.
    """

    IGlobal: IGlobal

    def open(self, obj: Entry):
        self._described = 0
        self._failed = 0

    def writeDocuments(self, documents: List[Doc]):
        total = len(documents)
        for index, doc in enumerate(documents, 1):
            if not doc.page_content:
                continue
            monitorStatus('Describing sections', f'{index}/{total}')
            try:
                description = self._describe(doc)
            except Exception as exc:
                # Keep the structured summary as page_content. It is a worse
                # search target than prose but still perfectly usable, so a
                # flaky LLM degrades quality rather than dropping the section.
                warning(f'describe_section: keeping the structured summary: {exc}')
                self._failed += 1
                continue

            if description:
                # Preserve the label dump: it is the audit trail for what the
                # description was derived from.
                doc.metadata.facet_summary = doc.page_content
                doc.page_content = description
                self._described += 1
        monitorStatus('')

    def _describe(self, doc: Doc) -> str:
        question = Question(
            type=QuestionType.QUESTION,
            role=(
                'You write concise, factual descriptions of passages of classical music '
                'for a search index.'
            ),
        )

        # addInstruction takes (title, instruction) -- two arguments, not one.
        # Calling it with a single string raised TypeError on every section and
        # silently fell back to the structured label dump for all of them.
        question.addInstruction(
            'Reliability of the input',
            'You are given facts about one passage of a recording. The bibliographic details '
            '(recording, performers, year) are reliable. The instrumentation, texture, tempo and '
            'mood labels were inferred by an audio model and may be wrong.',
        )
        question.addInstruction(
            'Do not invent',
            'You have NOT heard this audio. Describe only what the given facts support. Do not '
            'invent melodies, harmonies, dynamics, keys, movements or narrative that are not '
            'listed. If the labels look mutually inconsistent, describe the passage in more '
            'general terms rather than picking one and elaborating on it.',
        )
        question.addInstruction(
            'Length and style',
            f'Write at most {self.IGlobal.max_words} words as one paragraph, in the language a '
            'listener would use to search: what it sounds like and what it evokes. Do not repeat '
            'the timestamps. Do not use bullet points or headings.',
        )
        question.addInstruction('Output format', 'Reply with the description only, no preamble.')
        question.addQuestion(doc.page_content)

        result = self.instance.invoke(IInvokeLLM.Ask(question=question))
        text = (result.getText() or '').strip()
        if len(text) > 1 and text[0] == text[-1] and text[0] in '"\'':
            text = text[1:-1].strip()
        return text

    def close(self):
        if self._described or self._failed:
            debug(f'    describe_section: {self._described} described, {self._failed} kept as summary')
