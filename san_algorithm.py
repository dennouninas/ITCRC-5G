"""
=============================================================================
Algorithm 1: Semantic Activation Propagation (SAN)
=============================================================================
Reference: ITCRC-5G — Implicit Trust-based Contextual Recommendation
           with 5G-IoT (IEEE Access Submission)

Description:
    SAN propagates semantic activation through an OWL 2 DL ontology graph,
    starting from a visited POI concept, and constructs an enriched semantic
    user profile P(u) via priority-queue-driven controlled propagation with
    exponential depth decay and softmax normalization.

Input:
    - poi_id  : identifier of the visited Point of Interest (POI) p
    - ontology: Ontology object O = (C, P, I, A)
    - user_id : identifier of user u

Output:
    - profile : dict[concept_id -> normalized_weight]  (enriched profile P(u))

Parameters:
    - DECAY     (δ)  = 0.7   — depth decay factor
    - THRESHOLD      = 0.3   — minimum activation to propagate
    - MAX_DEPTH      = 3     — maximum propagation depth
=============================================================================
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Constants (Algorithm 1 hyperparameters)
# ---------------------------------------------------------------------------
DECAY: float = 0.7        # δ — depth decay factor
THRESHOLD: float = 0.3    # minimum activation threshold
MAX_DEPTH: int = 3        # maximum propagation depth


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Relation:
    """
    A directed ontological relation r with source concept, target concept,
    and semantic weight w(r) ∈ [0, 1].

    Attributes
    ----------
    source : str
        Identifier of the source concept.
    target : str
        Identifier of the target concept.
    weight : float
        Semantic weight w(r) ∈ [0, 1].
    relation_type : str
        OWL/RDF relation type (e.g., 'subClassOf', 'hasCategory', 'near').
    """
    source: str
    target: str
    weight: float
    relation_type: str = "subClassOf"

    def __post_init__(self) -> None:
        if not (0.0 <= self.weight <= 1.0):
            raise ValueError(
                f"Relation weight must be in [0, 1], got {self.weight}"
            )


@dataclass
class Ontology:
    """
    OWL 2 DL Ontology O = (C, P, I, A).

    Attributes
    ----------
    concepts    (C) : set of concept identifiers
    relations   (P) : list of directed Relation objects
    individuals (I) : mapping from POI identifiers to concept identifiers
    annotations (A) : mapping from concept identifiers to metadata dicts
    """
    concepts: set[str] = field(default_factory=set)
    relations: list[Relation] = field(default_factory=list)
    individuals: dict[str, str] = field(default_factory=dict)   # poi_id -> concept_id
    annotations: dict[str, dict[str, Any]] = field(default_factory=dict)

    def get_outgoing_relations(self, concept: str) -> list[Relation]:
        """Return all outgoing relations r where source(r) = concept."""
        return [r for r in self.relations if r.source == concept]

    def get_concept_of_poi(self, poi_id: str) -> str | None:
        """Return the ontological concept c_p associated with POI p."""
        return self.individuals.get(poi_id)


# ---------------------------------------------------------------------------
# Priority queue entry (max-heap via negated activation)
# ---------------------------------------------------------------------------

@dataclass(order=True)
class _PQEntry:
    """Internal entry for the max-priority queue (negated for heapq min-heap)."""
    neg_activation: float          # -activation for max-heap simulation
    concept: str = field(compare=False)
    depth: int = field(compare=False)


# ---------------------------------------------------------------------------
# Core SAN algorithm
# ---------------------------------------------------------------------------

def semantic_activation_propagation(
    poi_id: str,
    ontology: Ontology,
    user_id: str,
    decay: float = DECAY,
    threshold: float = THRESHOLD,
    max_depth: int = MAX_DEPTH,
) -> dict[str, float]:
    """
    Semantic Activation Propagation (SAN) — Algorithm 1.

    Propagates semantic activation through the ontology starting from the
    concept associated with the visited POI p, up to `max_depth` levels,
    retaining only concepts with activation above `threshold`.
    The resulting raw weights are normalized via softmax to produce P(u).

    Parameters
    ----------
    poi_id    : str   — identifier of the visited POI p
    ontology  : Ontology — O = (C, P, I, A)
    user_id   : str   — identifier of user u (for logging / future use)
    decay     : float — δ, depth decay factor (default 0.7)
    threshold : float — minimum activation to include in profile (default 0.3)
    max_depth : int   — maximum propagation depth (default 3)

    Returns
    -------
    profile : dict[str, float]
        Enriched semantic user profile P(u): concept_id -> normalized weight.

    Raises
    ------
    ValueError
        If the visited POI has no associated ontological concept in O.
    """

    # ------------------------------------------------------------------
    # Step 1 — Initialization
    # ------------------------------------------------------------------
    concept_poi: str | None = ontology.get_concept_of_poi(poi_id)
    if concept_poi is None:
        raise ValueError(
            f"POI '{poi_id}' has no associated concept in the ontology. "
            "Ensure it is registered in ontology.individuals."
        )

    # Raw activation accumulator: concept_id -> max activation seen
    raw_profile: dict[str, float] = {}

    # Priority queue Q ← {(c_p, 1.0, depth=0)}
    # Using a min-heap with negated activation to simulate max-heap
    pq: list[_PQEntry] = []
    heapq.heappush(pq, _PQEntry(
        neg_activation=-1.0,
        concept=concept_poi,
        depth=0
    ))

    # Track visited (concept, depth) pairs to avoid redundant expansions
    visited: set[tuple[str, int]] = set()

    print(f"\n[SAN] User: {user_id} | POI: {poi_id} | Root concept: {concept_poi}")
    print(f"[SAN] Parameters: δ={decay}, threshold={threshold}, max_depth={max_depth}")
    print("-" * 60)

    # ------------------------------------------------------------------
    # Step 2 — Controlled Propagation
    # ------------------------------------------------------------------
    while pq:
        entry: _PQEntry = heapq.heappop(pq)
        activation: float = -entry.neg_activation
        concept: str = entry.concept
        depth: int = entry.depth

        # Depth guard
        if depth >= max_depth:
            continue

        state = (concept, depth)
        if state in visited:
            continue
        visited.add(state)

        print(f"  [depth={depth}] Expanding: '{concept}' | activation={activation:.4f}")

        # Iterate over outgoing relations r where source(r) = concept
        for relation in ontology.get_outgoing_relations(concept):
            target_concept: str = relation.target
            w_r: float = relation.weight

            # Activation propagation formula:
            # act' = act × w(r) × δ^depth
            new_activation: float = activation * w_r * (decay ** depth)

            print(
                f"    → '{target_concept}' via [{relation.relation_type}] "
                f"w={w_r:.2f} | act'={new_activation:.4f}"
            )

            # Threshold gate
            if new_activation > threshold:
                # Keep maximum activation if concept seen multiple times
                if target_concept not in raw_profile or \
                        new_activation > raw_profile[target_concept]:
                    raw_profile[target_concept] = new_activation
                    print(f"      ✓ Added to profile with weight {new_activation:.4f}")

                # Enqueue for further propagation
                heapq.heappush(pq, _PQEntry(
                    neg_activation=-new_activation,
                    concept=target_concept,
                    depth=depth + 1
                ))
            else:
                print(f"      ✗ Below threshold ({new_activation:.4f} ≤ {threshold})")

    # Always include the root concept with full activation
    raw_profile[concept_poi] = max(raw_profile.get(concept_poi, 0.0), 1.0)

    # ------------------------------------------------------------------
    # Step 3 — Softmax Normalization
    # P(u)_i = exp(a_i) / Σ_j exp(a_j)
    # ------------------------------------------------------------------
    if not raw_profile:
        print("[SAN] Warning: empty profile after propagation.")
        return {}

    # Numerically stable softmax (subtract max before exp)
    max_act: float = max(raw_profile.values())
    exp_values: dict[str, float] = {
        c: math.exp(a - max_act) for c, a in raw_profile.items()
    }
    sum_exp: float = sum(exp_values.values())

    profile: dict[str, float] = {
        c: exp_val / sum_exp
        for c, exp_val in exp_values.items()
    }

    # Sort by descending weight for readability
    profile = dict(sorted(profile.items(), key=lambda x: x[1], reverse=True))

    # ------------------------------------------------------------------
    # Step 4 — Output
    # ------------------------------------------------------------------
    print("\n[SAN] Enriched semantic profile P(u):")
    print("-" * 60)
    for concept, weight in profile.items():
        bar = "█" * int(weight * 40)
        print(f"  {concept:<30s} {weight:.4f}  {bar}")
    print("-" * 60)

    return profile


# ---------------------------------------------------------------------------
# Demo ontology builder (minimal OWL 2 DL–inspired example)
# ---------------------------------------------------------------------------

def build_demo_ontology() -> Ontology:
    """
    Construct a minimal demonstration ontology for testing SAN.

    Concept hierarchy (partial):
        Restaurant
          ├─ ItalianRestaurant  (subClassOf, w=0.9)
          │     └─ PizzaPlace   (subClassOf, w=0.85)
          └─ QuietRestaurant    (subClassOf, w=0.75)
        CulturalSite
          └─ Museum             (subClassOf, w=0.8)
        OutdoorSpace
          └─ Park               (subClassOf, w=0.88)

    Individual: poi_42 → ItalianRestaurant
    """
    ontology = Ontology(
        concepts={
            "Restaurant", "ItalianRestaurant", "PizzaPlace",
            "QuietRestaurant", "CulturalSite", "Museum",
            "OutdoorSpace", "Park", "FamilyFriendly", "Romantic"
        },
        individuals={
            "poi_42": "ItalianRestaurant",
            "poi_07": "Museum",
            "poi_15": "Park",
        },
        annotations={
            "ItalianRestaurant": {"atmosphere": "warm", "noise": "moderate"},
            "PizzaPlace":        {"priceRange": "low-medium"},
            "QuietRestaurant":   {"noise": "low"},
            "Museum":            {"indoor": True, "cultural": True},
        }
    )
    ontology.relations = [
        # ItalianRestaurant relations
        Relation("ItalianRestaurant", "Restaurant",      weight=0.90, relation_type="subClassOf"),
        Relation("ItalianRestaurant", "PizzaPlace",      weight=0.85, relation_type="hasSubtype"),
        Relation("ItalianRestaurant", "QuietRestaurant", weight=0.60, relation_type="hasSimilarAtmosphere"),
        Relation("ItalianRestaurant", "Romantic",        weight=0.70, relation_type="suitableFor"),
        Relation("ItalianRestaurant", "FamilyFriendly",  weight=0.55, relation_type="suitableFor"),
        # Restaurant relations
        Relation("Restaurant",        "FamilyFriendly",  weight=0.65, relation_type="suitableFor"),
        # PizzaPlace relations
        Relation("PizzaPlace",        "FamilyFriendly",  weight=0.80, relation_type="suitableFor"),
        # Museum relations
        Relation("Museum",            "CulturalSite",    weight=0.95, relation_type="subClassOf"),
        Relation("Museum",            "FamilyFriendly",  weight=0.72, relation_type="suitableFor"),
        # Park relations
        Relation("Park",              "OutdoorSpace",    weight=0.92, relation_type="subClassOf"),
        Relation("Park",              "FamilyFriendly",  weight=0.88, relation_type="suitableFor"),
    ]
    return ontology


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("  Algorithm 1 — Semantic Activation Propagation (SAN)")
    print("  ITCRC-5G | IEEE Access")
    print("=" * 60)

    # Build demo ontology
    ontology = build_demo_ontology()

    # --- Test case 1: user visits an Italian restaurant ---
    profile_1 = semantic_activation_propagation(
        poi_id="poi_42",
        ontology=ontology,
        user_id="user_001",
    )

    # --- Test case 2: user visits a museum ---
    print("\n" + "=" * 60)
    profile_2 = semantic_activation_propagation(
        poi_id="poi_07",
        ontology=ontology,
        user_id="user_002",
    )

    # --- Test case 3: custom parameters ---
    print("\n" + "=" * 60)
    print("  Test 3: Stricter threshold (0.5) and shallower depth (2)")
    print("=" * 60)
    profile_3 = semantic_activation_propagation(
        poi_id="poi_42",
        ontology=ontology,
        user_id="user_003",
        threshold=0.5,
        max_depth=2,
    )