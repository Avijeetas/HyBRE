"""
Prompt templates used for the paper's experiments (standard and chain-of-thought).

Both templates are reproduced verbatim, character for character, from the prompts
recorded in the experiment logs, so that re-running them sends the LLM exactly the
same input. This includes a typo in the standard template ("with Yproviding"),
which is kept deliberately.
"""

STANDARD_HEADER = (
    "You are a knowledgeable biomedical researcher. Answer the following question with "
    "YES or NO, providing a concise, evidence-based explanation. Do not give medical advice or "
    "recommendations.\n\n"
)

COT_HEADER = (
    "You are a knowledgeable biomedical researcher. Answer the following question with "
    "YES or NO, providing a concise, evidence-based explanation. Do not give medical advice "
    "or recommendations.\n\n"
)


def format_chunks(chunks) -> str:
    """'Chunk 1:\\n<text>\\n\\nChunk 2:\\n<text>\\n\\n...'"""
    out = ""
    for i, c in enumerate(chunks, start=1):
        text = c.get("text", "") if isinstance(c, dict) else str(c)
        out += f"Chunk {i}:\n{text}\n\n"
    return out


def standard_prompt(question: str, query_doc: str, chunks: str) -> str:
    return (
        STANDARD_HEADER
        + f"**Based on the evidence provided, {question.lower()}\n\n"
        + f"**Query Document:**\n{query_doc}\n\n"
        + f"**Supporting Documents:**\n{chunks}\n"
        + "**Answer Format:**\n"
        + "Final Answer : YES or NO, followed by concise explanation citing evidence\n\n"
    )


def cot_prompt(question: str, query_doc: str, chunks: str) -> str:
    return (
        COT_HEADER
        + f"**Question:**\n{question}\n\n"
        + f"**Query Document:**\n{query_doc}\n"
        + f"\n**Supporting Documents:**\n{chunks}\n"
        + "\n**Instructions:**\n"
        + "1. Carefully analyze the Query Document and the Supporting Documents step by step.\n"
        + "2. Conclude with a YES or NO answer, followed by a brief justification.\n\n"
        + "**Answer Format:**\n"
        + "Step-by-step reasoning:\n"
        + "...\n"
        + "Final Answer :[YES/NO] [Brief justification]\n\n"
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
