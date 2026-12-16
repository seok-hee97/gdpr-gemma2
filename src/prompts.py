"""The user message for the GDPR assistant, shared by training, rejection generation,
evaluation and the app, so that a model is trained on the prompt it is used with."""

SYSTEM_PROMPT = (
    "You are a professional GDPR compliance assistant. Provide accurate, legal, "
    "and clear guidance based on the General Data Protection Regulation."
)


def question_text(instruction, input_text=None):
    """A dataset row's question: the instruction, then the input if there is one."""
    return f"{instruction}\n\n{input_text or ''}".strip()


def user_message(question, prompt_format="system"):
    """The content of the user turn.

    "system": the system prompt, then "Question: <question>". Gemma 2 has no system
        role, so the system prompt goes into the user turn.
    "question": the bare question. Models trained before 2026-12-16 (SFT v1/v2, every
        DPO run) were trained on this, while evaluation and the app sent "system".
    """
    if prompt_format == "system":
        return f"{SYSTEM_PROMPT}\n\nQuestion: {question}"
    if prompt_format == "question":
        return question
    raise ValueError(f"prompt_format must be 'system' or 'question', not {prompt_format!r}")
