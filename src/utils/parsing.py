import re

# Refined OPTION_PATTERN: requires a punctuation/tab separator
# OR at least 2 spaces
OPTION_PATTERN = re.compile(
    r"(?:^|\n)\s*([A-E])[\)\.\-\t]\s*(.+)",
)
INLINE_OPTION_PATTERN = re.compile(
    r"([A-E])[\)\.\-\t]\s*(.+?)(?=[A-E][\)\.\-\t]|$)",
)
SOURCE_PATTERN = re.compile(
    r"(Dispon[ií]vel em:.*|Acesso em:.*|\b[A-Z]{3,},\s+[A-Z]\..*)",
)
CLEAN_PATTERN = re.compile(r"(?i)(\w{3,})(?:\s*\1)+")


def clean_repetitive_patterns(text: str) -> str:
    """
    Remove sequências onde o mesmo token (3+ caracteres) se repete 2+ vezes
    seguidas, típico de marca d'água extraída como texto
    (ex: 'ENEM2024 ENEM2024 ENEM2024').
    Substitui a sequência inteira por uma única ocorrência.
    Aplica múltiplas passagens para remover todas as repetições encadeadas.
    Depois, remove watermarks conhecidos que sobram como única ocorrência.
    """
    prev = text
    result = CLEAN_PATTERN.sub(r"\1", text)
    while result != prev:
        prev = result
        result = CLEAN_PATTERN.sub(r"\1", result)
    # Remove known single-occurrence watermarks left after collapsing
    result = re.sub(r"(?i)\bENEM\d{4}\b", "", result)
    result = re.sub(r"\s{2,}", " ", result)
    return result.strip()


def _normalize_inline_options(text: str) -> str:
    """Converte alternativas inline (tabs ou mesmo parágrafo) em linhas."""
    # Pattern 1: tab-separated options (A\ttext.B\ttext)
    normalized = re.sub(r"([A-E])\t", r"\n\1\t", text)
    # Pattern 2: inline options with ) separator — only uppercase A-E
    # to avoid false positives
    normalized = re.sub(r"\b([A-E])\)\s*", r"\n\1) ", normalized)
    # Collapse multiple blank lines
    return re.sub(r"\n{3,}", "\n\n", normalized)


def parse_question_content(raw_text: str) -> dict:
    """
    Parses raw question text to separate statement, options (A-E), and sources.
    """
    normalized = _normalize_inline_options(raw_text)
    lines = normalized.splitlines()
    statement_lines = []
    options: dict[str, str] = {}
    sources = []

    current_option_label = None
    expected_label = "A"

    for line in lines:
        line_str = line.strip()
        if not line_str:
            continue

        opt_match = OPTION_PATTERN.match(line_str)
        if opt_match:
            label = opt_match.group(1).upper()
            if label == expected_label:
                text = opt_match.group(2).strip()
                options[label] = text
                current_option_label = label
                expected_label = {
                    "A": "B",
                    "B": "C",
                    "C": "D",
                    "D": "E",
                    "E": None,
                }.get(label)
                continue

        if SOURCE_PATTERN.search(line_str):
            sources.append(line_str)
            continue

        if current_option_label:
            options[current_option_label] += " " + line_str
            continue

        statement_lines.append(line_str)

    return {
        "statement": "\n".join(statement_lines),
        "options": [
            {"label": k, "text": v} for k, v in sorted(options.items())
        ],
        "sources": sources,
    }
