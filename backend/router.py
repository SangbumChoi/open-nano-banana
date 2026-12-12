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
