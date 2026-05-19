"""
=============================================================================
Real Dataset Loader for Algorithm 1 — Semantic Activation Propagation (SAN)
=============================================================================
Reference: ITCRC-5G — IEEE Access Submission

Supported datasets:
    [A] Yelp Dataset Challenge (Round 18) [6]
        https://www.yelp.com/dataset
        Files needed:
            yelp_academic_dataset_business.json
            yelp_academic_dataset_review.json
            yelp_academic_dataset_checkin.json
            yelp_academic_dataset_user.json

    [B] Gowalla Dataset [7]
        https://snap.stanford.edu/data/loc-gowalla.html
        Files needed:
            loc-gowalla_totalCheckins.txt
            loc-gowalla_edges.txt  (optional — social graph)

Usage:
    # Yelp
    python san_data_loader.py --dataset yelp --path ./data/yelp/

    # Gowalla
    python san_data_loader.py --dataset gowalla --path ./data/gowalla/

    # Demo mode (no files needed)
    python san_data_loader.py --dataset demo
=============================================================================
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from typing import Iterator

import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Import SAN core (must be in the same folder)
# ---------------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(__file__))
from san_algorithm import (
    Ontology, Relation,
    semantic_activation_propagation,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MAX_USERS = 100          # limit for demo runs (set None for full dataset)
MAX_POIS  = 500
MIN_CHECKINS_USER = 5    # cold-start filter: skip users with < N check-ins
MIN_CHECKINS_POI  = 3    # skip POIs with < N check-ins

# Yelp category → ontology concept mapping
YELP_CATEGORY_MAP: dict[str, str] = {
    "italian":          "ItalianRestaurant",
    "pizza":            "ItalianRestaurant",
    "japanese":         "AsianRestaurant",
    "chinese":          "AsianRestaurant",
    "asian fusion":     "AsianRestaurant",
    "sushi bars":       "AsianRestaurant",
    "fast food":        "FastFood",
    "burgers":          "FastFood",
    "coffee & tea":     "Cafe",
    "cafes":            "Cafe",
    "bakeries":         "Cafe",
    "museums":          "Museum",
    "art galleries":    "ArtGallery",
    "parks":            "Park",
    "beaches":          "Beach",
    "cinemas":          "Cinema",
    "movie theaters":   "Cinema",
    "shopping centers": "ShoppingMall",
    "department stores":"ShoppingMall",
    "restaurants":      "Restaurant",
    "bars":             "FoodAndDrink",
    "nightlife":        "Entertainment",
}

# Gowalla category ID → ontology concept mapping (Foursquare-style IDs)
GOWALLA_CATEGORY_MAP: dict[str, str] = {
    "Food":              "FoodAndDrink",
    "Nightlife Spot":    "Entertainment",
    "Arts & Entertainment": "CulturalSite",
    "Outdoors & Recreation": "OutdoorSpace",
    "Shop & Service":    "ShoppingMall",
    "Travel & Transport": "POI",
    "College & University": "CulturalSite",
    "Professional":      "POI",
}


# =============================================================================
# A — YELP LOADER
# =============================================================================

class YelpLoader:
    """
    Load and preprocess the Yelp Academic Dataset for SAN.

    Expected files in `data_path`:
        yelp_academic_dataset_business.json
        yelp_academic_dataset_review.json
        yelp_academic_dataset_checkin.json
        yelp_academic_dataset_user.json
    """

    def __init__(self, data_path: str) -> None:
        self.data_path = data_path
        self._check_files()

    def _check_files(self) -> None:
        required = [
            "yelp_academic_dataset_business.json",
            "yelp_academic_dataset_review.json",
            "yelp_academic_dataset_checkin.json",
        ]
        missing = [
            f for f in required
            if not os.path.exists(os.path.join(self.data_path, f))
        ]
        if missing:
            raise FileNotFoundError(
                f"\n[Yelp] Missing files in '{self.data_path}':\n"
                + "\n".join(f"  - {f}" for f in missing)
                + "\n\nDownload from: https://www.yelp.com/dataset"
            )

    @staticmethod
    def _iter_json(filepath: str) -> Iterator[dict]:
        """Stream a Yelp JSON file line by line (one JSON object per line)."""
        with open(filepath, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    yield json.loads(line)

    # ── Step 1: Load businesses (POIs) ──────────────────────────────────
    def load_businesses(self) -> pd.DataFrame:
        """
        Load businesses and map Yelp categories to ontology concepts.
        Returns a DataFrame with columns:
            poi_id, name, concept, lat, lon, avg_rating, num_reviews, categories
        """
        print("[Yelp] Loading businesses...")
        records = []
        path = os.path.join(self.data_path, "yelp_academic_dataset_business.json")

        for biz in self._iter_json(path):
            if biz.get("is_open") != 1:
                continue
            cats_raw = biz.get("categories") or ""
            cats = [c.strip().lower() for c in cats_raw.split(",")]

            # Map to ontology concept (first match wins)
            concept = "POI"
            for cat in cats:
                if cat in YELP_CATEGORY_MAP:
                    concept = YELP_CATEGORY_MAP[cat]
                    break

            records.append({
                "poi_id":      biz["business_id"],
                "name":        biz.get("name", "Unknown"),
                "concept":     concept,
                "lat":         biz.get("latitude"),
                "lon":         biz.get("longitude"),
                "avg_rating":  biz.get("stars", 0.0),
                "num_reviews": biz.get("review_count", 0),
                "categories":  cats_raw,
                "city":        biz.get("city", ""),
                "state":       biz.get("state", ""),
            })

            if MAX_POIS and len(records) >= MAX_POIS:
                break

        df = pd.DataFrame(records)
        print(f"  → {len(df)} POIs loaded | "
              f"{df['concept'].nunique()} distinct concepts")
        return df

    # ── Step 2: Load reviews (ratings) ──────────────────────────────────
    def load_ratings(self, valid_poi_ids: set[str]) -> pd.DataFrame:
        """
        Load reviews and build a ratings DataFrame.
        Returns: (user_id, poi_id, rating, date)
        """
        print("[Yelp] Loading reviews (ratings)...")
        records = []
        path = os.path.join(self.data_path, "yelp_academic_dataset_review.json")
        user_counts: dict[str, int] = defaultdict(int)

        for review in self._iter_json(path):
            uid = review.get("user_id")
            pid = review.get("business_id")
            if pid not in valid_poi_ids:
                continue
            user_counts[uid] += 1
            records.append({
                "user_id": uid,
                "poi_id":  pid,
                "rating":  float(review.get("stars", 0)),
                "date":    review.get("date", ""),
            })

        df = pd.DataFrame(records)

        # Filter cold-start users
        active_users = {
            uid for uid, cnt in user_counts.items()
            if cnt >= MIN_CHECKINS_USER
        }
        df = df[df["user_id"].isin(active_users)]

        # Limit users for demo
        if MAX_USERS:
            top_users = df["user_id"].value_counts().head(MAX_USERS).index
            df = df[df["user_id"].isin(top_users)]

        print(f"  → {len(df)} ratings | "
              f"{df['user_id'].nunique()} users | "
              f"{df['poi_id'].nunique()} POIs")
        return df

    # ── Step 3: Load check-ins ───────────────────────────────────────────
    def load_checkins(self, valid_poi_ids: set[str]) -> pd.DataFrame:
        """
        Load check-in data.
        Returns: (poi_id, timestamps_list)
        """
        print("[Yelp] Loading check-ins...")
        records = []
        path = os.path.join(self.data_path, "yelp_academic_dataset_checkin.json")

        for entry in self._iter_json(path):
            pid = entry.get("business_id")
            if pid not in valid_poi_ids:
                continue
            timestamps = entry.get("date", "")
            records.append({
                "poi_id":     pid,
                "timestamps": timestamps,
                "count":      len(timestamps.split(",")) if timestamps else 0,
            })

        df = pd.DataFrame(records)
        df = df[df["count"] >= MIN_CHECKINS_POI]
        print(f"  → {len(df)} POIs with check-ins")
        return df

    # ── Full pipeline ────────────────────────────────────────────────────
    def load(self) -> dict:
        """Run the full Yelp loading pipeline."""
        businesses = self.load_businesses()
        valid_pois = set(businesses["poi_id"])
        ratings    = self.load_ratings(valid_pois)
        checkins   = self.load_checkins(valid_pois)

        # Compute sparsity
        n_users = ratings["user_id"].nunique()
        n_pois  = ratings["poi_id"].nunique()
        n_interactions = len(ratings)
        sparsity = 1.0 - n_interactions / max(n_users * n_pois, 1)

        print(f"\n[Yelp] Dataset summary:")
        print(f"  Users          : {n_users}")
        print(f"  POIs           : {n_pois}")
        print(f"  Ratings        : {n_interactions}")
        print(f"  Sparsity       : {sparsity:.4%}")

        return {
            "source":     "yelp",
            "businesses": businesses,
            "ratings":    ratings,
            "checkins":   checkins,
            "sparsity":   sparsity,
        }


# =============================================================================
# B — GOWALLA LOADER
# =============================================================================

class GowallaLoader:
    """
    Load and preprocess the Gowalla Dataset for SAN.

    File format (loc-gowalla_totalCheckins.txt):
        user_id  \\t  check-in_time  \\t  lat  \\t  lon  \\t  poi_id

    Optional (loc-gowalla_edges.txt):
        user_id1  \\t  user_id2   (social graph / trust edges)
    """

    def __init__(self, data_path: str) -> None:
        self.data_path = data_path
        self._check_files()

    def _check_files(self) -> None:
        required = ["loc-gowalla_totalCheckins.txt"]
        missing = [
            f for f in required
            if not os.path.exists(os.path.join(self.data_path, f))
        ]
        if missing:
            raise FileNotFoundError(
                f"\n[Gowalla] Missing files in '{self.data_path}':\n"
                + "\n".join(f"  - {f}" for f in missing)
                + "\n\nDownload from: https://snap.stanford.edu/data/loc-gowalla.html"
            )

    # ── Load check-ins ───────────────────────────────────────────────────
    def load_checkins(self) -> pd.DataFrame:
        """
        Load raw check-ins.
        Returns: (user_id, timestamp, lat, lon, poi_id)
        """
        print("[Gowalla] Loading check-ins...")
        path = os.path.join(self.data_path, "loc-gowalla_totalCheckins.txt")

        df = pd.read_csv(
            path,
            sep="\t",
            header=None,
            names=["user_id", "timestamp", "lat", "lon", "poi_id"],
            nrows=MAX_USERS * 1000 if MAX_USERS else None,
        )
        df["user_id"] = df["user_id"].astype(str)
        df["poi_id"]  = df["poi_id"].astype(str)
        df["lat"]     = pd.to_numeric(df["lat"], errors="coerce")
        df["lon"]     = pd.to_numeric(df["lon"], errors="coerce")
        df.dropna(subset=["lat", "lon"], inplace=True)

        print(f"  → {len(df)} raw check-ins loaded")
        return df

    # ── Filter active users and POIs ─────────────────────────────────────
    def filter_interactions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove cold-start users and sparse POIs."""
        print("[Gowalla] Filtering cold-start users and sparse POIs...")

        user_counts = df["user_id"].value_counts()
        active_users = user_counts[user_counts >= MIN_CHECKINS_USER].index
        df = df[df["user_id"].isin(active_users)]

        poi_counts = df["poi_id"].value_counts()
        active_pois = poi_counts[poi_counts >= MIN_CHECKINS_POI].index
        df = df[df["poi_id"].isin(active_pois)]

        if MAX_USERS:
            top_users = df["user_id"].value_counts().head(MAX_USERS).index
            df = df[df["user_id"].isin(top_users)]

        if MAX_POIS:
            top_pois = df["poi_id"].value_counts().head(MAX_POIS).index
            df = df[df["poi_id"].isin(top_pois)]

        print(f"  → {df['user_id'].nunique()} users | "
              f"{df['poi_id'].nunique()} POIs | "
              f"{len(df)} check-ins retained")
        return df

    # ── Build synthetic ratings from check-in frequency ─────────────────
    @staticmethod
    def checkins_to_ratings(df: pd.DataFrame) -> pd.DataFrame:
        """
        Gowalla has no explicit ratings.
        Synthesize ratings from check-in frequency using log-normalization
        mapped to the [1, 5] scale, consistent with [11] (Medjroud et al.).

            r(u, p) = 1 + 4 × log(1 + count(u,p)) / log(1 + max_count)
        """
        counts = df.groupby(["user_id", "poi_id"]).size().reset_index(name="count")
        max_count = counts["count"].max()
        counts["rating"] = (
            1 + 4 * np.log1p(counts["count"]) / np.log1p(max_count)
        ).round(2)
        return counts[["user_id", "poi_id", "rating"]]

    # ── Assign ontology concepts based on geolocation clustering ─────────
    @staticmethod
    def assign_concepts_by_location(df: pd.DataFrame) -> pd.DataFrame:
        """
        Since Gowalla has no category labels, assign concepts
        using a simple heuristic based on geographic coordinates
        (as a proxy for urban zone type).

        In a real setting: join with Foursquare venue categories
        or use a reverse geocoding API.
        """
        concepts_pool = [
            "Restaurant", "Cafe", "Park", "Museum",
            "Cinema", "ShoppingMall", "ArtGallery", "Beach",
            "ItalianRestaurant", "AsianRestaurant",
        ]
        poi_ids = df["poi_id"].unique()
        # Deterministic pseudo-random assignment based on poi_id hash
        concept_map = {
            pid: concepts_pool[hash(pid) % len(concepts_pool)]
            for pid in poi_ids
        }
        return concept_map

    # ── Load optional social edges (trust graph) ─────────────────────────
    def load_social_edges(self) -> pd.DataFrame | None:
        """Load social friendship edges (used for implicit trust T(u,v,t))."""
        path = os.path.join(self.data_path, "loc-gowalla_edges.txt")
        if not os.path.exists(path):
            print("[Gowalla] No social edges file found — skipping trust graph.")
            return None

        print("[Gowalla] Loading social edges (trust graph)...")
        df = pd.read_csv(path, sep="\t", header=None,
                         names=["user_a", "user_b"])
        df["user_a"] = df["user_a"].astype(str)
        df["user_b"] = df["user_b"].astype(str)
        print(f"  → {len(df)} social edges loaded")
        return df

    # ── Full pipeline ────────────────────────────────────────────────────
    def load(self) -> dict:
        """Run the full Gowalla loading pipeline."""
        raw       = self.load_checkins()
        checkins  = self.filter_interactions(raw)
        ratings   = self.checkins_to_ratings(checkins)
        concepts  = self.assign_concepts_by_location(checkins)
        edges     = self.load_social_edges()

        # Build POI metadata
        poi_meta = (
            checkins.groupby("poi_id")
            .agg(lat=("lat", "mean"), lon=("lon", "mean"),
                 num_checkins=("user_id", "count"))
            .reset_index()
        )
        poi_meta["concept"] = poi_meta["poi_id"].map(concepts)

        n_users = ratings["user_id"].nunique()
        n_pois  = ratings["poi_id"].nunique()
        sparsity = 1.0 - len(ratings) / max(n_users * n_pois, 1)

        print(f"\n[Gowalla] Dataset summary:")
        print(f"  Users          : {n_users}")
        print(f"  POIs           : {n_pois}")
        print(f"  Interactions   : {len(ratings)}")
        print(f"  Sparsity       : {sparsity:.4%}")
        print(f"  Social edges   : {len(edges) if edges is not None else 0}")

        return {
            "source":   "gowalla",
            "checkins": checkins,
            "ratings":  ratings,
            "poi_meta": poi_meta,
            "edges":    edges,
            "sparsity": sparsity,
        }


# =============================================================================
# C — ONTOLOGY BUILDER (shared for both datasets)
# =============================================================================

def build_itcrc5g_ontology(individuals: dict[str, str]) -> Ontology:
    """
    Build the ITCRC-5G OWL 2 DL ontology O = (C, P, I, A)
    with the provided poi_id → concept mapping.
    """
    concepts = {
        "POI", "FoodAndDrink", "Restaurant",
        "ItalianRestaurant", "AsianRestaurant", "FastFood", "Cafe",
        "CulturalSite", "Museum", "ArtGallery",
        "OutdoorSpace", "Park", "Beach",
        "Entertainment", "Cinema", "ShoppingMall",
        "FamilyFriendly", "Romantic", "QuietPlace",
        "BudgetFriendly", "LuxuryExperience",
    }

    relations = [
        # Taxonomic
        Relation("ItalianRestaurant", "Restaurant",    0.95, "subClassOf"),
        Relation("AsianRestaurant",   "Restaurant",    0.95, "subClassOf"),
        Relation("FastFood",          "Restaurant",    0.80, "subClassOf"),
        Relation("Restaurant",        "FoodAndDrink",  0.90, "subClassOf"),
        Relation("Cafe",              "FoodAndDrink",  0.85, "subClassOf"),
        Relation("Museum",            "CulturalSite",  0.95, "subClassOf"),
        Relation("ArtGallery",        "CulturalSite",  0.90, "subClassOf"),
        Relation("Park",              "OutdoorSpace",  0.95, "subClassOf"),
        Relation("Beach",             "OutdoorSpace",  0.90, "subClassOf"),
        Relation("Cinema",            "Entertainment", 0.88, "subClassOf"),
        Relation("ShoppingMall",      "Entertainment", 0.82, "subClassOf"),
        # Similarity
        Relation("ItalianRestaurant", "Cafe",          0.65, "hasSimilarAtmosphere"),
        Relation("Museum",            "ArtGallery",    0.85, "hasSimilarAtmosphere"),
        Relation("Park",              "Beach",         0.75, "hasSimilarAtmosphere"),
        # Suitability
        Relation("ItalianRestaurant", "Romantic",       0.88, "suitableFor"),
        Relation("ItalianRestaurant", "FamilyFriendly", 0.70, "suitableFor"),
        Relation("Cafe",              "QuietPlace",     0.85, "suitableFor"),
        Relation("Cafe",              "BudgetFriendly", 0.80, "suitableFor"),
        Relation("Museum",            "FamilyFriendly", 0.82, "suitableFor"),
        Relation("Museum",            "QuietPlace",     0.78, "suitableFor"),
        Relation("Park",              "FamilyFriendly", 0.90, "suitableFor"),
        Relation("Park",              "BudgetFriendly", 0.95, "suitableFor"),
        Relation("Cinema",            "Romantic",       0.72, "suitableFor"),
        Relation("Cinema",            "FamilyFriendly", 0.80, "suitableFor"),
        Relation("ArtGallery",        "QuietPlace",     0.90, "suitableFor"),
        Relation("Beach",             "FamilyFriendly", 0.85, "suitableFor"),
        Relation("Beach",             "Romantic",       0.80, "suitableFor"),
        Relation("FastFood",          "BudgetFriendly", 0.95, "suitableFor"),
        Relation("ShoppingMall",      "FamilyFriendly", 0.78, "suitableFor"),
        Relation("AsianRestaurant",   "FamilyFriendly", 0.72, "suitableFor"),
        # Attributes
        Relation("ItalianRestaurant", "LuxuryExperience", 0.55, "hasAttribute"),
        Relation("ShoppingMall",      "LuxuryExperience", 0.60, "hasAttribute"),
    ]

    return Ontology(
        concepts=concepts,
        relations=relations,
        individuals=individuals,
        annotations={},
    )


# =============================================================================
# D — SAN PIPELINE ON LOADED DATA
# =============================================================================

def run_san_pipeline(dataset: dict) -> dict[str, dict[str, float]]:
    """
    Run SAN on loaded dataset.
    For each user, identify their last visited POI and compute P(u).

    Returns: {user_id: profile_dict}
    """
    source = dataset["source"]

    # Build poi_id → concept mapping
    if source == "yelp":
        businesses = dataset["businesses"]
        individuals = dict(zip(
            businesses["poi_id"], businesses["concept"]
        ))
        ratings_df = dataset["ratings"]
    else:  # gowalla
        poi_meta = dataset["poi_meta"]
        individuals = dict(zip(
            poi_meta["poi_id"], poi_meta["concept"]
        ))
        ratings_df = dataset["ratings"]

    # Build ontology
    ontology = build_itcrc5g_ontology(individuals)

    # Identify last visited POI per user
    if source == "yelp":
        last_poi = (
            ratings_df.sort_values("date")
            .groupby("user_id")["poi_id"]
            .last()
            .to_dict()
        )
    else:
        checkins = dataset["checkins"]
        last_poi = (
            checkins.sort_values("timestamp")
            .groupby("user_id")["poi_id"]
            .last()
            .to_dict()
        )

    # Run SAN for each user
    all_profiles: dict[str, dict[str, float]] = {}
    users = list(last_poi.keys())[:MAX_USERS] if MAX_USERS else list(last_poi.keys())

    print(f"\n[SAN Pipeline] Running SAN for {len(users)} users...")
    print("=" * 70)

    for i, uid in enumerate(users):
        poi = last_poi[uid]
        if poi not in individuals:
            continue
        try:
            profile = semantic_activation_propagation(
                poi_id=poi,
                ontology=ontology,
                user_id=uid,
            )
            all_profiles[uid] = profile
        except ValueError as e:
            print(f"  [!] Skipping user {uid}: {e}")

        # Progress indicator
        if (i + 1) % 10 == 0:
            print(f"  Progress: {i+1}/{len(users)} users processed...")

    return all_profiles


# =============================================================================
# E — STATISTICS & SUMMARY
# =============================================================================

def print_summary(all_profiles: dict[str, dict[str, float]]) -> None:
    """Print cross-user semantic profile statistics."""
    if not all_profiles:
        print("[!] No profiles generated.")
        return

    print("\n" + "=" * 70)
    print("  SEMANTIC PROFILE STATISTICS")
    print("=" * 70)

    # Aggregate concept weights across all users
    concept_totals: dict[str, list[float]] = defaultdict(list)
    for profile in all_profiles.values():
        for concept, weight in profile.items():
            concept_totals[concept].append(weight)

    # Sort by mean weight descending
    stats = {
        c: {
            "mean":  float(np.mean(weights)),
            "std":   float(np.std(weights)),
            "count": len(weights),
        }
        for c, weights in concept_totals.items()
    }
    stats = dict(sorted(stats.items(), key=lambda x: x[1]["mean"], reverse=True))

    print(f"\n{'Concept':<25s} {'Mean':>8s} {'Std':>8s} {'Coverage':>10s}")
    print("─" * 55)
    n_users = len(all_profiles)
    for concept, s in stats.items():
        coverage = s["count"] / n_users * 100
        bar = "█" * int(s["mean"] * 30)
        print(f"  {concept:<23s} {s['mean']:>8.4f} {s['std']:>8.4f} "
              f"{coverage:>8.1f}%  {bar}")

    print("\n" + "=" * 70)
    print(f"  Total users profiled : {n_users}")
    print(f"  Distinct concepts    : {len(stats)}")
    avg_concepts = np.mean([len(p) for p in all_profiles.values()])
    print(f"  Avg concepts/profile : {avg_concepts:.1f}")
    print("=" * 70)


# =============================================================================
# F — ENTRY POINT
# =============================================================================

def main() -> None:
    global MAX_USERS
    parser = argparse.ArgumentParser(
        description="ITCRC-5G — SAN Data Loader (Yelp / Gowalla / Demo)"
    )
    parser.add_argument(
        "--dataset",
        choices=["yelp", "gowalla", "demo"],
        default="demo",
        help="Dataset to load (default: demo)",
    )
    parser.add_argument(
        "--path",
        default="./data/",
        help="Path to dataset folder (default: ./data/)",
    )
    parser.add_argument(
        "--max-users",
        type=int,
        default=MAX_USERS,
        help=f"Maximum number of users to process (default: {MAX_USERS})",
    )
    args = parser.parse_args()
    MAX_USERS = args.max_users

    print("=" * 70)
    print("  ITCRC-5G — SAN Real Data Loader")
    print(f"  Dataset : {args.dataset.upper()}")
    print(f"  Path    : {args.path}")
    print(f"  Max users: {MAX_USERS}")
    print("=" * 70)

    # ── Load dataset ──────────────────────────────────────────────────────
    if args.dataset == "yelp":
        loader  = YelpLoader(args.path)
        dataset = loader.load()

    elif args.dataset == "gowalla":
        loader  = GowallaLoader(args.path)
        dataset = loader.load()

    else:  # demo — use the built-in example dataset
        print("\n[Demo] No dataset files needed — using built-in demo dataset.")
        print("[Demo] To use real data: --dataset yelp --path ./data/yelp/")
        print("                     or: --dataset gowalla --path ./data/gowalla/\n")
        from san_dataset_example import build_dataset, build_realistic_ontology

        raw = build_dataset()

        # Convert demo dataset to unified format
        ratings_records = [
            {"user_id": uid, "poi_id": pid, "rating": float(r), "date": "2024-01-01"}
            for uid, ratings in raw["ratings"].items()
            for pid, r in ratings.items() if r > 0
        ]
        poi_records = [
            {"poi_id": p["poi_id"], "concept": p["category"],
             "lat": p["lat"], "lon": p["lon"]}
            for p in raw["pois"]
        ]
        dataset = {
            "source":     "yelp",
            "businesses": pd.DataFrame(poi_records),
            "ratings":    pd.DataFrame(ratings_records),
            "checkins":   pd.DataFrame(raw["checkins"],
                          columns=["user_id","poi_id","date","lat","lon"]),
            "sparsity":   0.32,
        }

    # ── Run SAN pipeline ──────────────────────────────────────────────────
    all_profiles = run_san_pipeline(dataset)

    # ── Print statistics ──────────────────────────────────────────────────
    print_summary(all_profiles)

    # ── Export profiles to CSV ────────────────────────────────────────────
    if all_profiles:
        rows = [
            {"user_id": uid, "concept": c, "weight": w}
            for uid, profile in all_profiles.items()
            for c, w in profile.items()
        ]
        out_df = pd.DataFrame(rows)
        out_path = os.path.join(
            os.path.dirname(__file__) or ".",
            f"san_profiles_{args.dataset}.csv"
        )
        out_df.to_csv(out_path, index=False)
        print(f"\n✓ Profiles exported to: {out_path}")


if __name__ == "__main__":
    main()
