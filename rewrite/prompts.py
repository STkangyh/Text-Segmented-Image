"""MLLM rewrite prompt (버전 관리).

prompt를 바꾸면 새 키(v2, ...)를 추가하고 config의 rewrite.prompt_version 을 바꾼다.
기존 버전을 수정하지 말 것 — rewrites.json meta에 기록된 버전과 내용이 달라진다.
"""

PROMPTS = {
    "v1": (
        "You are given an image and a query that refers to one or more objects in the image.\n"
        "Query: \"{query}\"\n\n"
        "Look at the image, decide which object(s) the query refers to, and answer with a short "
        "noun phrase (1 to 4 words) that names the target so that an open-vocabulary segmentation "
        "model can find it, for example: \"red umbrella\", \"dog\", \"steering wheel\".\n"
        "Rules: output only the noun phrase; no sentence, no explanation, no punctuation; "
        "do not describe its location; use a plural noun if there are several targets."
    ),
}


def build_prompt(query: str, version: str) -> str:
    if version not in PROMPTS:
        raise KeyError(f"prompt_version {version!r} 없음. 사용 가능: {list(PROMPTS)}")
    return PROMPTS[version].format(query=query)


def clean_noun_phrase(raw: str, max_words: int = 6) -> str:
    """MLLM 출력에서 noun phrase만 추출: 첫 줄, 따옴표·마침표·'Answer:' 제거, 소문자."""
    text = raw.strip().splitlines()[0] if raw.strip() else ""
    for prefix in ("answer:", "noun phrase:", "target:", "the answer is"):
        if text.lower().startswith(prefix):
            text = text[len(prefix):]
    text = text.strip().strip("\"'`*").strip().rstrip(".!?,;:").strip("\"'`*").strip()
    words = text.split()
    if len(words) > max_words:
        words = words[:max_words]
    return " ".join(words).lower()
