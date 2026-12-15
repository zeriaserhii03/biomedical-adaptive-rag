"""
Extraction of biomedical entities, numerical/clinical attributes, and semantic
relations (Entity-Attribute-Relation, E-A-R) from BioASQ snippets and abstracts.

Module architecture:
1. NER: scispaCy (en_core_sci_sm / en_core_web_sm) for biomedical terms,
   with deterministic regex/heuristic fallback when spaCy is unavailable.
2. Attribute Extractor: Regular expressions for dosages, percentages,
   confidence intervals (95% CI), p-values, hazard/odds ratios (HR, OR),
   and fold changes.
3. Attribute-Entity Linking: Character-distance binding of attributes to
   nearest biomedical entities within a configurable window.
4. Triplet Parser: Deterministic dependency tree parsing for
   (Subject, Predicate/Relation, Object) triplets.
"""

import argparse
import os
import re
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

import spacy
from spacy.tokens import Span
from tqdm import tqdm

from src.config import DEFAULT_SPACY_MODEL, DEFAULT_SPLITS_DIR
from src.utils import get_logger, load_json, save_json

logger = get_logger("02_ear_extractor")

# Biomedical attribute regex patterns
ATTR_PATTERNS: Dict[str, re.Pattern] = {
    "percentage": re.compile(r"\b\d+(?:\.\d+)?\s*%", re.IGNORECASE),
    "dosage_unit": re.compile(
        r"\b\d+(?:\.\d+)?\s*(?:mg|μg|ug|ml|g|kg|mmol|mol|nm|um|mm|iu|mg/kg|mg/ml|u/l)\b",
        re.IGNORECASE,
    ),
    "statistical": re.compile(
        r"(?:p\s*[<>=]\s*0?\.\d+)|(?:95%\s*ci\s*\[?[\d\.\s,\-–]+\]?)|(?:(?:or|hr|rr)\s*=\s*\d+(?:\.\d+)?)",
        re.IGNORECASE,
    ),
    "fold_change": re.compile(
        r"\b\d+(?:\.\d+)?(?:-|–|\s+to\s+)\d+(?:\.\d+)?|\b\d+(?:\.\d+)?-fold\b",
        re.IGNORECASE,
    ),
    "numeric_value": re.compile(r"\b\d+(?:\.\d+)?\b"),
}

FALLBACK_ENTITY_PATTERN = re.compile(r"\b(?:[A-Z0-9]{2,}|[A-Z][a-z]{3,}(?:-[a-z]+)?)\b")
FALLBACK_STOPWORDS = frozenset(
    {"this", "that", "these", "those", "with", "from", "were", "been", "have", "shown"}
)

SUBJECT_DEPS = frozenset({"nsubj", "nsubjpass", "csubj", "csubjpass"})
OBJECT_DEPS = frozenset({"dobj", "pobj", "attr", "acomp", "dative"})


def load_spacy_model(
    model_name: str = DEFAULT_SPACY_MODEL,
    allow_download: bool = True,
) -> Optional[Any]:
    """Load scispaCy model with fallback to en_core_web_sm."""
    try:
        nlp_model = spacy.load(model_name)
        logger.info("Successfully loaded model: %s", model_name)
        return nlp_model
    except OSError:
        logger.info("Model %s not found. Attempting to load en_core_web_sm...", model_name)

    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        if not allow_download:
            return None
        logger.info("Downloading base model en_core_web_sm...")
        try:
            subprocess.run(
                [sys.executable, "-m", "spacy", "download", "en_core_web_sm"],
                check=True,
            )
            return spacy.load("en_core_web_sm")
        except Exception as exc:
            logger.warning("Could not download en_core_web_sm: %s", exc)
            return None


def extract_attributes(text: str) -> List[Dict[str, Any]]:
    """Extract numerical and clinical attributes with their character offsets."""
    attributes: List[Dict[str, Any]] = []
    seen_spans = set()

    for attr_type, pattern in ATTR_PATTERNS.items():
        for match in pattern.finditer(text):
            span = (match.start(), match.end())
            if span not in seen_spans:
                seen_spans.add(span)
                attributes.append(
                    {
                        "text": match.group(0).strip(),
                        "type": attr_type,
                        "start": match.start(),
                        "end": match.end(),
                    }
                )

    attributes.sort(key=lambda x: x["start"])
    return attributes


def link_attributes_to_entities(
    entities: List[Dict[str, Any]],
    attributes: List[Dict[str, Any]],
    max_char_distance: int = 120,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Link attributes to nearest biomedical entities based on character distance."""
    linked_entities = [{**e, "attributes": []} for e in entities]
    linked_attributes: List[Dict[str, Any]] = []

    for attr in attributes:
        attr_dict = dict(attr)
        best_entity_idx: Optional[int] = None
        min_distance = float("inf")

        for idx, ent in enumerate(linked_entities):
            if attr["end"] <= ent["start"]:
                dist = ent["start"] - attr["end"]
            elif ent["end"] <= attr["start"]:
                dist = attr["start"] - ent["end"]
            else:
                dist = 0

            if dist < min_distance and dist < max_char_distance:
                min_distance = dist
                best_entity_idx = idx

        if best_entity_idx is not None:
            best_ent = linked_entities[best_entity_idx]
            attr_dict["associated_entity"] = best_ent["text"]
            if attr["text"] not in best_ent["attributes"]:
                best_ent["attributes"].append(attr["text"])
        else:
            attr_dict["associated_entity"] = None

        linked_attributes.append(attr_dict)

    return linked_entities, linked_attributes


def extract_triplets_from_sentence(
    sent: Span,
    entities: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Deterministic dependency syntax analysis:
    identifies triplets (Subject, Predicate/Relation, Object) and associates them with entities.
    """
    triplets: List[Dict[str, Any]] = []
    sent_ents = [e for e in entities if e["start"] >= sent.start_char and e["end"] <= sent.end_char]

    for token in sent:
        if token.pos_ not in ("VERB", "AUX"):
            continue

        subjs = [w for w in token.lefts if w.dep_ in SUBJECT_DEPS]
        objs = [w for w in token.rights if w.dep_ in OBJECT_DEPS]

        for prep in (w for w in token.rights if w.dep_ == "prep"):
            objs.extend(p for p in prep.rights if p.dep_ == "pobj")

        if not (subjs and objs):
            continue

        for subj in subjs:
            s_text = " ".join(t.text for t in subj.subtree).lower()
            s_matched = [e["text"] for e in sent_ents if e["text"].lower() in s_text]
            subj_final = s_matched[0] if s_matched else subj.lemma_

            for obj in objs:
                o_text = " ".join(t.text for t in obj.subtree).lower()
                o_matched = [e["text"] for e in sent_ents if e["text"].lower() in o_text]
                obj_final = o_matched[0] if o_matched else obj.lemma_

                linked_attrs = []
                for e in sent_ents:
                    if e["text"] in (subj_final, obj_final):
                        linked_attrs.extend(e.get("attributes", []))

                triplets.append(
                    {
                        "subject": subj_final,
                        "predicate": token.lemma_,
                        "object": obj_final,
                        "attributes": sorted(set(linked_attrs)),
                        "sentence": sent.text.strip(),
                        "start_char": sent.start_char,
                        "end_char": sent.end_char,
                    }
                )

    return triplets


def _parse_ear_fallback(
    text: str, raw_attributes: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Regex/heuristic fallback E-A-R extraction when spaCy is unavailable."""
    entities: List[Dict[str, Any]] = []
    seen_words = set()

    for match in FALLBACK_ENTITY_PATTERN.finditer(text):
        word = match.group(0)
        low = word.lower()
        if low not in FALLBACK_STOPWORDS and low not in seen_words:
            seen_words.add(low)
            entities.append(
                {
                    "text": word,
                    "label": "BIOMEDICAL_ENTITY",
                    "start": match.start(),
                    "end": match.end(),
                    "attributes": [],
                }
            )

    for attr in raw_attributes:
        for ent in entities:
            if abs(attr["start"] - ent["start"]) < 80:
                ent["attributes"].append(attr["text"])
                break

    triplets: List[Dict[str, Any]] = []
    if len(entities) >= 2:
        for i in range(min(4, len(entities) - 1)):
            triplets.append(
                {
                    "subject": entities[i]["text"],
                    "predicate": "associated_with",
                    "object": entities[i + 1]["text"],
                    "attributes": entities[i].get("attributes", []),
                    "sentence": text[:150],
                }
            )

    return {"entities": entities, "attributes": raw_attributes, "triplets": triplets}


class EARExtractor:
    """Lazy-initialized E-A-R extractor to avoid heavy model loading at import time."""

    def __init__(self, model_name: str = DEFAULT_SPACY_MODEL, allow_download: bool = True):
        self.model_name = model_name
        self.allow_download = allow_download
        self._nlp: Optional[Any] = None
        self._initialized = False

    @property
    def nlp(self) -> Optional[Any]:
        if not self._initialized:
            self._nlp = load_spacy_model(self.model_name, allow_download=self.allow_download)
            self._initialized = True
        return self._nlp

    def parse(self, text: str) -> Dict[str, Any]:
        """Full cycle of E-A-R structure extraction from text."""
        if not text or not text.strip():
            return {"entities": [], "attributes": [], "triplets": []}

        raw_attributes = extract_attributes(text)
        nlp_model = self.nlp
        if nlp_model is None:
            return _parse_ear_fallback(text, raw_attributes)

        doc = nlp_model(text)

        entities: List[Dict[str, Any]] = []
        seen_ent = set()
        for ent in doc.ents:
            ent_text = ent.text.strip()
            key = (ent.start_char, ent.end_char, ent_text)
            if key not in seen_ent and len(ent_text) > 1:
                seen_ent.add(key)
                entities.append(
                    {
                        "text": ent_text,
                        "label": ent.label_,
                        "start": ent.start_char,
                        "end": ent.end_char,
                    }
                )

        linked_entities, linked_attributes = link_attributes_to_entities(entities, raw_attributes)

        all_triplets: List[Dict[str, Any]] = []
        for sent in doc.sents:
            all_triplets.extend(extract_triplets_from_sentence(sent, linked_entities))

        return {
            "entities": linked_entities,
            "attributes": linked_attributes,
            "triplets": all_triplets,
        }


_DEFAULT_EXTRACTOR: Optional[EARExtractor] = None


def parse_ear(text: str) -> Dict[str, Any]:
    """Convenience function using a lazily initialized default EARExtractor."""
    global _DEFAULT_EXTRACTOR
    if _DEFAULT_EXTRACTOR is None:
        _DEFAULT_EXTRACTOR = EARExtractor()
    return _DEFAULT_EXTRACTOR.parse(text)


def process_bioasq_split(
    input_path: str,
    output_path: str,
    extractor: Optional[EARExtractor] = None,
) -> None:
    """Process BioASQ JSON file containing questions and snippets."""
    if not os.path.exists(input_path):
        logger.error("File %s not found.", input_path)
        return

    active_extractor = extractor or EARExtractor()
    data = load_json(input_path)
    questions = data.get("questions", [])

    total_entities = 0
    total_attributes = 0
    total_triplets = 0

    split_name = os.path.basename(input_path).replace(".json", "")
    pbar = tqdm(questions, desc=f"E-A-R Extraction ({split_name})", unit="q", dynamic_ncols=True)
    for q in pbar:
        for snippet in q.get("snippets", []):
            ear_data = active_extractor.parse(snippet.get("text", ""))
            snippet["entities"] = ear_data["entities"]
            snippet["attributes"] = ear_data["attributes"]
            snippet["triplets"] = ear_data["triplets"]

            total_entities += len(ear_data["entities"])
            total_attributes += len(ear_data["attributes"])
            total_triplets += len(ear_data["triplets"])

        q["query_ear"] = active_extractor.parse(q.get("body", ""))
        pbar.set_postfix(
            {"ents": total_entities, "attrs": total_attributes, "trips": total_triplets}
        )

    save_json(data, output_path)
    logger.info("Saved: %s", output_path)
    logger.info(
        "Statistics: Entities: %d, Attributes: %d, Triplets: %d",
        total_entities,
        total_attributes,
        total_triplets,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Deterministic E-A-R Extractor for BioASQ.")
    parser.add_argument(
        "--input_dir", type=str, default=DEFAULT_SPLITS_DIR, help="Directory containing dataset splits"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=DEFAULT_SPLITS_DIR,
        help="Directory for saving E-A-R annotated data",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    extractor = EARExtractor()
    for split in ("train", "dev", "test"):
        in_file = os.path.join(args.input_dir, f"{split}.json")
        out_file = os.path.join(args.output_dir, f"{split}_ear.json")
        if os.path.exists(in_file):
            logger.info("--- Running E-A-R extraction for %s ---", split)
            process_bioasq_split(in_file, out_file, extractor=extractor)
