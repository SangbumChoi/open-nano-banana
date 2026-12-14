"""English tool selection. Only local, allow-listed operations."""
import os
from functools import lru_cache

PROMPT = """Plan tools for an English photo request. Return only JSON.
targets: up to six short English object names for localization or instance masks, [] for plain Q&A.
ocr: true only if reading letters or signs is required.
depth: true only for distance ordering. Do not answer the question.
Format {"targets":[],"ocr":false,"depth":false}"""


@lru_cache(maxsize=1)
def model():
    from llama_cpp import Llama
    return Llama(model_path=os.environ["ROUTER_GGUF"], n_ctx=2048, n_threads=4, verbose=False)


def small_route(query):
    from llama_cpp import LlamaGrammar
    grammar = LlamaGrammar.from_string(r'''
root ::= "{" ws "\"targets\"" ws ":" ws "[" ws (noun (ws "," ws noun){0,5})? ws "]" ws "," ws "\"ocr\"" ws ":" ws flag ws "," ws "\"depth\"" ws ":" ws flag ws "}"
noun ::= "\"" [a-zA-Z] [a-zA-Z -]{0,39} "\""
flag ::= "true" | "false"
ws ::= [ \t\n]{0,4}
''', verbose=False)
    prompt = (f"<|im_start|>system\n{PROMPT}<|im_end|>\n<|im_start|>user\n"
              f"{query}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return model()(prompt, max_tokens=120, temperature=0, grammar=grammar,
                   stop=["<|im_end|>"])["choices"][0]["text"]


def decide(instruction):
    from llama_cpp import LlamaGrammar
    import json
    schema = {"type": "object", "properties": {
        "intent": {"type": "string"},
        "targets": {"type": "array", "items": {"type": "string"}, "maxItems": 6},
        "tools": {"type": "array", "maxItems": 6, "items": {"type": "string",
                  "enum": ["segment", "ocr", "depth", "normals", "pose", "recolor"]}},
        "color": {"type": "string"}},
        "required": ["intent", "targets", "tools", "color"], "additionalProperties": False}
    grammar = LlamaGrammar.from_json_schema(json.dumps(schema), verbose=False)
    prompt = (f"<|im_start|>user\n{instruction}<|im_end|>\n"
              "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return model()(prompt, max_tokens=190, temperature=0, grammar=grammar)["choices"][0]["text"]


def constrain(query, route):
    """Gate costly actions on explicit English evidence while retaining model targets."""
    import re
    q = query.lower()
    def asks(pattern):
        return bool(re.search(r"\b(?:" + pattern + r")\b", q))
    tools = set(route["tools"])
    cues = {
        "ocr": "read|transcribe|translate|ocr|signage|brand name|inscription|writing",
        "pose": "keypoints?|key points?|posture|poses?|joints?|skeleton|body landmarks",
        "depth": "depth|closest|nearest|farthest|distance|nearer|farther|in front of|behind",
        "normals": "normal maps?|surface normals?",
        "recolor": "recolou?r|paint|tint|dye|change (?:the )?colou?r",
    }
    for name, pattern in cues.items():
        if asks(pattern):
            tools.add(name)
        elif name in ("pose", "depth", "normals", "recolor") or len(tools) > 2:
            tools.discard(name)
    if not asks(cues["ocr"]) and asks("segment|locate|describe|identify"):
        tools.discard("ocr")
    if asks("segment|mask|locate|isolate|highlight|closest|nearest|farthest|identify"):
        tools.add("segment")
    elif "pose" in tools or "ocr" in tools:
        tools.discard("segment")
    targets = [t for t in route["targets"] if t.lower() not in {*cues, "segment"}]
    if "segment" in tools and "recolor" not in tools:
        # A transcription is not an object category for the mask decoder.
        if "ocr" in tools and asks("storefront|shopfront|store front|shop front") and asks("name|address"):
            targets = ["storefront sign", "storefront"]
        if asks("korean|tteokbokki|topokki|soondae"):
            # SAM's English food vocabulary can confuse Korean sundae with ice cream.
            terms = {"tteokbokki":"rice cakes", "topokki":"rice cakes",
                     "sundae":"blood sausage", "soondae":"blood sausage",
                     "fried items":"fried food"}
            targets = list(dict.fromkeys(terms.get(t.casefold(),t) for t in targets))
        defects = re.search(r"\b(?:segment|locate|mask) (?:the )?(?:visible )?((?:scratches|scuffs|dents|cracks)(?: (?:or|and) (?:scratches|scuffs|dents|cracks))*)\b", q)
        if defects:
            targets = re.split(" or | and ", defects[1])
    if "recolor" in tools:
        match = re.search(r"recolou?r (?:all |the )?([a-z -]+?) (?:to )?([a-z]+)[.!?]?$", q)
        if match:
            targets = [match[1]]
            route = dict(route, color=match[2])
    return dict(route, tools=sorted(tools), targets=targets)
