"""
Standard and chain-of-thought (CoT) prompt templates (paper, Figure 2).

Both prompts contain the role, the question, the query document (title and
abstract), the top-ranked supporting chunks and the answer format. The CoT prompt
adds step-by-step reasoning instructions.
"""

ROLE = ("You are a knowledgeable biomedical researcher. "
        "Answer YES or NO with a concise, evidence-based explanation.")

ANSWER_FORMAT = "Final Answer: YES or NO, followed by a concise explanation."

COT_INSTRUCTIONS = (
    "1. Carefully analyze the Query Document and Supporting Documents step by step.\n"
    "2. Conclude with a YES or NO answer, followed by a brief justification."
)


def format_chunks(chunks) -> str:
    """'Chunk 1: <text>\\nChunk 2: <text>\\n...'"""
    lines = []
    for i, c in enumerate(chunks, start=1):
        text = c.get("text", "") if isinstance(c, dict) else str(c)
        lines.append(f"Chunk {i}: {text}")
    return "\n".join(lines)


def _sections(question: str, query_doc: str, chunks: str) -> str:
    return (
        f"**Role:**\n{ROLE}\n\n"
        f"**Question:**\n{question}\n\n"
        f"**Query Document:**\n{query_doc}\n\n"
        f"**Supporting Documents:**\n{chunks}\n\n"
    )


def standard_prompt(question: str, query_doc: str, chunks: str) -> str:
    return _sections(question, query_doc, chunks) + f"**Answer Format:**\n{ANSWER_FORMAT}\n"


def cot_prompt(question: str, query_doc: str, chunks: str) -> str:
    return (
        _sections(question, query_doc, chunks)
        + f"**Instructions:**\n{COT_INSTRUCTIONS}\n\n"
        + f"**Answer Format:**\n{ANSWER_FORMAT}\n"
    )


def build_prompt(row, col: str, top_k: int, method: str):
    """
    Prompt for one candidate pair, using the first `top_k` chunks of column `col`.
    Returns None when the pair has no retrieved chunks.
    """
    chunks = row[col]
    if chunks is None or len(chunks) == 0:
        return None
    chunk_block = format_chunks(list(chunks)[:top_k])
    if not chunk_block.strip():
        return None
    builder = cot_prompt if method == "cot" else standard_prompt
    return builder(row["generic_question"], row["text"], chunk_block)
