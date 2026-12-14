"""Small, inspectable query planner for the first local task graph."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
try:
    from .config import QWEN_VL_ID
except ImportError:
    from config import QWEN_VL_ID


@dataclass(frozen=True)
class TaskNode:
    id: str
    task: str
    depends_on: tuple[str, ...]
    model: str
    output: str

    def to_dict(self) -> dict[str, object]:
        row = asdict(self)
        row["depends_on"] = list(self.depends_on)
        return row


MODEL_FOR_TASK = {
    # SAM 3 unifies text grounding and promptable concept segmentation in one call.
    "regions": ("facebook/sam3", "object_regions_and_masks"),
    "depth": ("depth-anything/DA3-SMALL", "relative_depth_map"),
    # One compact VLM serves OCR and open-ended visual understanding.
    "ocr": (QWEN_VL_ID, "recognized_text"),
    "caption": (QWEN_VL_ID, "visual_answer"),
    "synthesis": (QWEN_VL_ID, "grounded_answer"),
}

_SEGMENT = re.compile(r"\b(segment|segmentation|mask|isolate|cut out|extract the object)\b|분할|마스크|영역 지정|분리|잘라내", re.I)
_OCR = re.compile(r"\b(read|ocr|text|label|sign|license plate|translate)\b|읽|문자|글자|텍스트|라벨|간판|표지판", re.I)
_SPATIAL = re.compile(r"\b(nearest|closest|farthest|furthest|depth|distance|nearer|farther|in front of|behind)\b|가장 가까|가까운|가장 먼|깊이|거리|앞에|뒤에", re.I)
_GROUND = re.compile(r"\b(find|locate|detect|identify|where|point to|which|select|highlight|around)\b|찾아|어디|가리켜|검출|선택|표시", re.I)
_CAPTION = re.compile(
    r"\b(describe|caption|summari[sz]e|what is in|what's in|what do you see|"
    r"identify|classify|compare|explain|how to|how is)\b|"
    r"설명|묘사|무엇|뭐가|어떤|비교|분류|정체|어떻게", re.I)
_TARGET = re.compile(
    r"\b(?:nearest|closest|farthest|furthest)\s+(?:the\s+)?([a-z][a-z-]*)"
    r"|\b(?:segment|mask|isolate|find|locate|detect|identify|select|point to|around|show|highlight|where is)"
    r"\s+(?:the\s+|a\s+|an\s+)?((?:red|blue|green|yellow|black|white|left|right|small|large)\s+)?"
    r"([a-z][a-z-]*(?:\s+[a-z][a-z-]*){0,2})",
    re.I,
)
_TARGET_CONTEXT = re.compile(
    r"\b(?:label|text|logo|sign|plate)\s+(?:on|of|in)\s+(?:the\s+)?"
    r"(?:(?:nearest|closest|farthest|furthest)\s+)?([a-z][a-z-]*(?:\s+[a-z][a-z-]*)?)", re.I)


def target_phrase(query: str) -> str | None:
    spatial_match = re.search(
        r"\b(?:which|what)\s+(?:of\s+the\s+\w+\s+)?([a-z][a-z-]*)\s+"
        r"(?:is|are)\s+(?:the\s+)?(?:nearest|closest|farthest|furthest)\b", query, re.I)
    if spatial_match:
        return spatial_match.group(1).lower()
    context_match = _TARGET_CONTEXT.search(query)
    if context_match:
        return context_match.group(1).strip().lower()
    match = _TARGET.search(query)
    if not match:
        return None
    if match.group(1):
        return match.group(1).strip().lower()
    color = match.group(2) or ""
    noun_phrase = match.group(3) or ""
    words = f"{color} {noun_phrase}".strip().lower().split()
    stop = {"on", "in", "at", "with", "that", "this", "it", "from", "the", "to", "of",
            "and", "or", "segment", "mask", "isolate", "extract", "cut", "out", "find", "locate"}
    words = [word for word in words if word not in stop]
    return " ".join(words) or None


def plan_query(query: str) -> list[TaskNode]:
    """Return a compact task DAG; keep routing deterministic and reviewable."""
    q = query.strip()
    if not q:
        raise ValueError("query must not be empty")

    wants_segment = bool(_SEGMENT.search(q))
    wants_ocr = bool(_OCR.search(q))
    wants_depth = bool(_SPATIAL.search(q))
    target = target_phrase(q)
    wants_regions = wants_segment or wants_depth or bool(_GROUND.search(q))

    # A spatial or OCR question about a named object needs candidate regions first.
    if target and (wants_ocr or wants_depth):
        wants_regions = True

    tasks: list[str] = []
    if wants_regions:
        tasks.append("regions")
    if wants_depth:
        tasks.append("depth")
    if wants_ocr:
        tasks.append("ocr")
    if wants_depth:
        tasks.append("synthesis")
    if _CAPTION.search(q):
        tasks.append("caption")
    if not tasks:
        tasks = ["caption"]

    nodes: list[TaskNode] = []
    regions_id: str | None = None
    for task in tasks:
        model, output = MODEL_FOR_TASK[task]
        dependencies: tuple[str, ...] = ()
        if task in {"ocr", "depth"} and regions_id:
            dependencies = (regions_id,)
        elif task == "synthesis":
            dependencies = tuple(node.id for node in nodes if node.task in {"regions", "depth"})
        node = TaskNode(id=f"{task}_1", task=task, depends_on=dependencies, model=model, output=output)
        nodes.append(node)
        if task == "regions":
            regions_id = node.id
    return nodes


def validate_plan(plan: list[TaskNode]) -> None:
    seen: set[str] = set()
    for node in plan:
        if node.task not in MODEL_FOR_TASK:
            raise ValueError(f"unknown task: {node.task}")
        if node.id in seen:
            raise ValueError(f"duplicate task node: {node.id}")
        if any(dep not in seen for dep in node.depends_on):
            raise ValueError(f"task {node.id} depends on a missing or later node")
        seen.add(node.id)
