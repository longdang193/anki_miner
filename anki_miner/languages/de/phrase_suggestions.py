"""Conservative German verbal expression proposals from an existing dependency parse.

No dictionary inventory is packaged. These strings are search keys, not suggestions:
the caller must obtain an exact offline dictionary headword match before showing one.
The source spans always refer to actual components, never a reconstructed sentence.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

PhraseProposal = tuple[str, tuple[tuple[int, int], ...]]

# TIGER labels used by de_dep_news_trf. Subject, coordination and clause links
# do not license a phrase by merely sharing a sentence.
_NOMINAL_OBJECT = frozenset({"oa", "da", "og", "pd", "cvc"})
_MODIFIER = frozenset({"mo", "pd", "oc", "svp"})
_PREPOSITION = frozenset({"op", "mo", "mnr", "cvc"})
_NOMINAL_CHILD = frozenset({"nk", "pnc"})
_MAX_PROPOSALS = 48


@dataclass(frozen=True, slots=True)
class _Node:
    index: int
    head: int
    dep: str
    start: int
    end: int
    surface: str
    lemma: str
    pos: str
    tag: str


def propose_phrases(sentence: str, tokens: Sequence[Any]) -> tuple[PhraseProposal, ...]:
    """Enumerate bounded, connected phrase keys for exact dictionary lookup.

    Supports verb/nominal, predicative/adverbial, reflexive and prepositional
    constructions. Inflected components are attested by their offsets.
    """
    nodes: list[_Node] = []
    children: dict[int, list[_Node]] = defaultdict(list)
    nodes_by_token: dict[int, _Node] = {}
    joined_particles: dict[int, Any] = {}
    for token in tokens:
        feat = token.feature
        metadata = getattr(feat, "dependency", None)
        if metadata is None:
            continue
        index, head, dep, start, end = metadata
        if not (0 <= start < end <= len(sentence)) or sentence[start:end] != token.surface:
            continue
        lemma = feat.lemma
        if not isinstance(lemma, str) or not lemma or any(c.isspace() for c in lemma):
            continue
        node = _Node(index, head, dep, start, end, token.surface, lemma, feat.pos1, feat.pos2)
        nodes.append(node)
        nodes_by_token[id(token)] = node
        if (particle := getattr(feat, "joined_particle", None)) is not None:
            joined_particles[index] = particle
        if index != head:
            children[head].append(node)

    proposals: dict[PhraseProposal, None] = {}

    def add(expression: str, *parts: _Node) -> None:
        if len(proposals) >= _MAX_PROPOSALS or len(expression) > 120:
            return
        spans = tuple(sorted({(part.start, part.end) for part in parts}))
        if len(spans) < 2 or any(a[1] > b[0] for a, b in zip(spans, spans[1:], strict=False)):
            return
        # Reject across punctuation/clause breaks, but allow discontinuous
        # constituents inside the same dependency tree (V2 word order).
        if any(c in sentence[spans[0][0] : spans[-1][1]] for c in ".!?;\n"):
            return
        proposals[(expression, spans)] = None

    for verb in nodes:
        if verb.pos not in {"VERB", "AUX"} or not verb.lemma.isalpha():
            continue
        verb_parts: tuple[_Node, ...] = (verb,)
        if verb.index in joined_particles:
            # A normalized compound verb names BOTH components. Use only the
            # particle consumed by morphology (not a token with matching text
            # or all svp children). Without validated source evidence, fail
            # closed rather than displaying a partial citation.
            particle_node = nodes_by_token.get(id(joined_particles[verb.index]))
            if (
                particle_node is None
                or particle_node.head != verb.index
                or particle_node.dep != "svp"
                or particle_node.pos != "PART"
            ):
                continue
            verb_parts = (verb, particle_node)
        dependents = children[verb.index]
        reflexives = [d for d in dependents if d.tag == "PRF" and d.dep in _NOMINAL_OBJECT]
        for reflexive in reflexives:
            add(f"sich {verb.lemma}", reflexive, *verb_parts)
        for dependent in dependents:
            if len(verb_parts) > 1 and dependent.dep == "svp":
                continue  # never treat a competing particle as another verb component
            if dependent.pos == "NOUN" and dependent.dep in _NOMINAL_OBJECT:
                add(f"{dependent.lemma} {verb.lemma}", dependent, *verb_parts)
                for reflexive in reflexives:
                    add(f"sich {dependent.lemma} {verb.lemma}", reflexive, dependent, *verb_parts)
                for article in children[dependent.index]:
                    if article.tag == "ART" and article.dep == "nk":
                        add(
                            f"{article.surface.lower()} {dependent.lemma} {verb.lemma}", article, dependent, *verb_parts
                        )
            elif dependent.pos in {"ADJ", "ADV"} and dependent.dep in _MODIFIER:
                add(f"{dependent.lemma} {verb.lemma}", dependent, *verb_parts)
            elif dependent.pos == "ADP" and dependent.dep in _PREPOSITION:
                for noun in children[dependent.index]:
                    if noun.pos not in {"NOUN", "PRON", "PROPN"} or noun.dep not in _NOMINAL_CHILD:
                        continue
                    if noun.pos == "NOUN":
                        add(f"{dependent.surface.lower()} {noun.lemma} {verb.lemma}", dependent, noun, *verb_parts)
                        for article in children[noun.index]:
                            if article.tag == "ART" and article.dep == "nk":
                                add(
                                    f"{dependent.surface.lower()} {article.surface.lower()} {noun.lemma} {verb.lemma}",
                                    dependent,
                                    article,
                                    noun,
                                    *verb_parts,
                                )
                    for reflexive in reflexives if dependent.dep == "op" else ():
                        # A real prepositional complement licenses an open-slot
                        # dictionary form, not the invention of a source word.
                        for placeholder in ("etwas", "etw."):
                            add(
                                f"sich {dependent.lemma.lower()} {placeholder} {verb.lemma}",
                                reflexive,
                                dependent,
                                noun,
                                *verb_parts,
                            )
    return tuple(proposals)
