from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from rag.config import RagSettings
from rag.models import EmbeddingBatch, QueryAspect, QueryVariant, SearchCandidate
from rag.retrieval import HybridRetriever
from rag.service import RagService


class _FakeEmbeddingClient:
    async def encode_documents(self, texts: list[str]) -> EmbeddingBatch:
        return EmbeddingBatch(
            dense_vectors=[[0.01] * 64 for _ in texts],
            sparse_vectors=[],
            model_version="fake-embedding",
            dimension=64,
        )


class _FakeRepository:
    def __init__(self) -> None:
        self.dense_limits: list[int] = []
        self.fts_limits: list[int] = []
        self.entity_seed_calls = 0

    async def dense_candidates(
        self,
        _vector: list[float],
        limit: int,
        _filters: Any,
    ) -> list[SearchCandidate]:
        self.dense_limits.append(limit)
        return [
            SearchCandidate(
                passage_id=f"dense_{index}",
                source_id=f"source_{index % 3}",
                text=f"N2 conflict monitoring dense passage {index}",
                dense_score=1.0 - index / 100.0,
            )
            for index in range(min(limit, 8))
        ]

    async def fts_search(
        self,
        _query: str,
        limit: int,
        _filters: Any,
    ) -> list[SearchCandidate]:
        self.fts_limits.append(limit)
        return [
            SearchCandidate(
                passage_id=f"fts_{index}",
                source_id=f"source_{index % 4}",
                text=f"N2 cognitive control FTS passage {index}",
                fts_score=1.0 - index / 100.0,
                matched_terms=["N2", "control"],
            )
            for index in range(min(limit, 8))
        ]

    async def entity_ids_for_passages(self, _passage_ids: list[str]) -> list[str]:
        self.entity_seed_calls += 1
        raise AssertionError("fast retrieval must not prepare passage graph seeds")


@pytest.mark.asyncio
async def test_fast_retrieval_keeps_core_recall_but_skips_graph_preparation(
    tmp_path: Path,
) -> None:
    settings = RagSettings(
        _env_file=None,
        data_dir=tmp_path / "rag",
        route_document_filter_enabled=False,
        llamaindex_enabled=False,
        embedding_sparse_enabled=False,
        fast_max_query_variants=2,
        fast_recall_per_channel_limit=8,
        fast_candidate_limit=6,
        rerank_selection_pool_size=3,
    )
    repository = _FakeRepository()
    retriever = HybridRetriever(
        settings,
        repository,
        embedding_client=_FakeEmbeddingClient(),
    )

    outcome = await retriever.retrieve(
        "N2 conflict monitoring ERP evidence",
        graph_strategy="fast",
    )

    assert repository.entity_seed_calls == 0
    assert repository.dense_limits and max(repository.dense_limits) <= 8
    assert repository.fts_limits and max(repository.fts_limits) <= 8
    assert len(outcome.query_variants) <= 2
    assert len(outcome.candidates) <= 6
    assert outcome.graph_paths == []
    assert outcome.graph_gate.should_run is False
    assert "strategy_fast_no_graphrag" in outcome.graph_gate.reasons
    assert (
        outcome.timings["raw_fused_candidate_count"] > outcome.timings["post_prune_candidate_count"]
    )


def test_fast_prune_preserves_query_variant_coverage() -> None:
    variants = [
        QueryVariant(text="original", source="original"),
        QueryVariant(text="aspect", source="aspect"),
    ]
    candidates = [
        SearchCandidate(
            passage_id=f"p{index}",
            source_id="source",
            text=f"candidate {index}",
            rrf_score=1.0 / (index + 1),
            metadata={
                "query_variant_hits": [{"variant": "original" if index % 2 == 0 else "aspect"}]
            },
        )
        for index in range(20)
    ]

    pruned = HybridRetriever._fast_prune_candidates(candidates, variants, limit=5)

    assert len(pruned) == 5
    covered = {
        hit["variant"] for candidate in pruned for hit in candidate.metadata["query_variant_hits"]
    }
    assert covered == {"original", "aspect"}


def test_near_duplicate_penalty_uses_lightweight_shingles() -> None:
    prefix = "N2 conflict monitoring cognitive control response inhibition " * 30
    candidates = [
        SearchCandidate(
            passage_id=f"p{index}",
            source_id="same_source",
            text=f"{prefix} tail {index}",
            rrf_score=1.0 - index / 100.0,
        )
        for index in range(6)
    ]

    ranked = HybridRetriever._near_duplicate_penalty(candidates)

    penalized = [
        candidate
        for candidate in ranked
        if candidate.metadata.get("near_duplicate_method") == "token_shingle_containment_v1"
    ]
    assert len(penalized) >= 4


class _PrecisionRepository:
    def __init__(self, rows: list[dict[str, str]]) -> None:
        self.rows = rows
        self.entity_seed_calls = 0

    async def dense_candidates(
        self,
        _vector: list[float],
        limit: int,
        _filters: Any,
    ) -> list[SearchCandidate]:
        return [
            SearchCandidate(
                **row,
                dense_score=1.0 - index / 100.0,
            )
            for index, row in enumerate(self.rows[:limit])
        ]

    async def fts_search(
        self,
        _query: str,
        limit: int,
        _filters: Any,
    ) -> list[SearchCandidate]:
        return [
            SearchCandidate(
                **row,
                fts_score=1.0 - index / 100.0,
            )
            for index, row in enumerate(self.rows[:limit])
        ]

    async def entity_ids_for_passages(self, _passage_ids: list[str]) -> list[str]:
        self.entity_seed_calls += 1
        raise AssertionError("fast retrieval must not prepare passage graph seeds")


def _precision_retriever(tmp_path: Path, rows: list[dict[str, str]]) -> HybridRetriever:
    settings = RagSettings(
        _env_file=None,
        data_dir=tmp_path / "rag",
        route_document_filter_enabled=False,
        llamaindex_enabled=False,
        embedding_sparse_enabled=False,
        fast_max_query_variants=2,
        fast_recall_per_channel_limit=8,
        fast_candidate_limit=3,
        rerank_selection_pool_size=3,
    )
    return HybridRetriever(
        settings,
        _PrecisionRepository(rows),
        embedding_client=_FakeEmbeddingClient(),
    )


@pytest.mark.asyncio
async def test_p300_amplitude_erp_prefers_explicit_target_over_alpha_erd(tmp_path: Path) -> None:
    retriever = _precision_retriever(
        tmp_path,
        [
            {
                "passage_id": "alpha_erd",
                "source_id": "source_alpha",
                "text": "Alpha ERD amplitude decreased during attention.",
            },
            {
                "passage_id": "p50",
                "source_id": "source_p50",
                "text": "The P50 component amplitude indexes sensory gating.",
            },
            {
                "passage_id": "generic_erp",
                "source_id": "source_generic",
                "text": "ERP amplitude is commonly measured relative to baseline.",
            },
            {
                "passage_id": "p300",
                "source_id": "source_p300",
                "text": "P300 amplitude is larger for rare target stimuli.",
            },
        ],
    )

    outcome = await retriever.retrieve("P300 amplitude ERP", graph_strategy="fast")

    assert outcome.candidates[0].passage_id == "p300"
    assert outcome.candidates[0].metadata["query_signal_target_alignment"] == "match"
    assert outcome.candidates[0].metadata["query_signal_target_hits"] == ["P300"]
    assert any(candidate.passage_id == "generic_erp" for candidate in outcome.candidates)
    assert not outcome.candidates[0].passage_id.startswith("alpha")


@pytest.mark.asyncio
async def test_p300_versus_n200_prioritizes_both_targets_over_p50(tmp_path: Path) -> None:
    retriever = _precision_retriever(
        tmp_path,
        [
            {
                "passage_id": "p50",
                "source_id": "source_p50",
                "text": "P50 is an early ERP component.",
            },
            {
                "passage_id": "alpha",
                "source_id": "source_alpha",
                "text": "Alpha oscillatory activity differs between conditions.",
            },
            {
                "passage_id": "p300",
                "source_id": "source_p300",
                "text": "P300 is a positive ERP component observed after targets.",
            },
            {
                "passage_id": "n200",
                "source_id": "source_n200",
                "text": "N200 is a negative ERP component preceding P300.",
            },
        ],
    )

    outcome = await retriever.retrieve(
        "P300 versus N200 component",
        graph_strategy="fast",
    )

    top_two = {candidate.passage_id for candidate in outcome.candidates[:2]}
    assert top_two == {"p300", "n200"}
    assert "p50" not in top_two
    assert all(
        candidate.metadata["query_signal_target_alignment"] == "match"
        for candidate in outcome.candidates[:2]
    )


@pytest.mark.asyncio
async def test_frontal_theta_alpha_band_preserves_both_requested_bands(tmp_path: Path) -> None:
    retriever = _precision_retriever(
        tmp_path,
        [
            {
                "passage_id": "beta",
                "source_id": "source_beta",
                "text": "Frontal beta band power increased.",
            },
            {
                "passage_id": "generic_frontal",
                "source_id": "source_generic",
                "text": "Frontal EEG power reflects cortical dynamics.",
            },
            {
                "passage_id": "theta",
                "source_id": "source_theta",
                "text": "Frontal theta band power increased during conflict.",
            },
            {
                "passage_id": "alpha",
                "source_id": "source_alpha",
                "text": "Frontal alpha band power decreased during attention.",
            },
        ],
    )

    outcome = await retriever.retrieve(
        "frontal theta alpha band",
        graph_strategy="fast",
    )

    top_two = {candidate.passage_id for candidate in outcome.candidates[:2]}
    assert top_two == {"theta", "alpha"}
    assert "beta" not in top_two
    assert {
        target
        for candidate in outcome.candidates[:2]
        for target in candidate.metadata["query_signal_target_hits"]
    } == {"theta", "alpha"}


def test_target_alignment_is_soft_and_keeps_generic_and_conflicting_candidates(
    tmp_path: Path,
) -> None:
    retriever = _precision_retriever(tmp_path, [])
    ranked = retriever._annotate_aspect_coverage(
        [
            SearchCandidate(
                passage_id="target",
                source_id="target_source",
                text="P300 amplitude is measured as a mean voltage.",
                rrf_score=1.0,
            ),
            SearchCandidate(
                passage_id="generic",
                source_id="generic_source",
                text="ERP amplitude can be measured over a predefined window.",
                rrf_score=1.0,
            ),
            SearchCandidate(
                passage_id="conflict",
                source_id="conflict_source",
                text="Alpha ERD amplitude can decrease after stimulation.",
                rrf_score=1.0,
            ),
        ],
        [QueryAspect.COMPONENT, QueryAspect.MEASUREMENT],
        component_names=["P300"],
        frequency_bands=[],
    )

    assert [candidate.passage_id for candidate in ranked] == [
        "target",
        "generic",
        "conflict",
    ]
    assert {candidate.passage_id for candidate in ranked} == {
        "target",
        "generic",
        "conflict",
    }
    assert ranked[0].metadata["query_signal_target_rrf_factor"] > 1.0
    assert ranked[1].metadata["query_signal_target_rrf_factor"] == 1.0
    assert ranked[2].metadata["query_signal_target_rrf_factor"] < 1.0


def test_balanced_rerank_pool_reserves_explicit_targets(tmp_path: Path) -> None:
    service = RagService.__new__(RagService)
    service.settings = RagSettings(_env_file=None, data_dir=tmp_path / "rag")
    candidates = [
        SearchCandidate(
            passage_id="alpha",
            source_id="source_alpha",
            text="Alpha ERD",
            rrf_score=1.0,
            metadata={
                "query_signal_target_names": ["P300", "N200"],
                "query_signal_target_hits": [],
            },
        ),
        SearchCandidate(
            passage_id="p50",
            source_id="source_p50",
            text="P50",
            rrf_score=0.95,
            metadata={
                "query_signal_target_names": ["P300", "N200"],
                "query_signal_target_hits": [],
            },
        ),
        SearchCandidate(
            passage_id="generic",
            source_id="source_generic",
            text="Generic ERP",
            rrf_score=0.90,
            metadata={
                "query_signal_target_names": ["P300", "N200"],
                "query_signal_target_hits": [],
            },
        ),
        SearchCandidate(
            passage_id="p300",
            source_id="source_p300",
            text="P300",
            rrf_score=0.40,
            metadata={
                "query_signal_target_names": ["P300", "N200"],
                "query_signal_target_hits": ["P300"],
            },
        ),
        SearchCandidate(
            passage_id="n200",
            source_id="source_n200",
            text="N200",
            rrf_score=0.35,
            metadata={
                "query_signal_target_names": ["P300", "N200"],
                "query_signal_target_hits": ["N200"],
            },
        ),
    ]

    pool, metadata = service._balanced_rerank_pool(
        candidates,
        pool_size=3,
        query_variants=[],
        requested_aspects=[QueryAspect.COMPONENT],
    )

    assert [candidate.passage_id for candidate in pool[:2]] == ["p300", "n200"]
    assert pool[0].source_id == "source_p300"
    assert pool[1].source_id == "source_n200"
    assert metadata["reason_counts"]["query_target:P300"] == 1
    assert metadata["reason_counts"]["query_target:N200"] == 1
