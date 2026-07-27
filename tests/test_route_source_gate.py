from pipeline.route_clarification import (
    DB_LABEL,
    PDF_LABEL,
    assess_route_evidence,
    select_confident_route,
)


def test_live_data_query_can_override_prior_documentation_context():
    scores = {DB_LABEL: 0.832, PDF_LABEL: 0.766, "vague": 0.649}

    assert select_confident_route(
        scores,
        min_score=0.70,
        min_margin=0.06,
    ) == DB_LABEL


def test_ranked_live_data_query_can_override_prior_documentation_context():
    scores = {DB_LABEL: 0.741, PDF_LABEL: 0.627, "vague": 0.632}

    assert select_confident_route(
        scores,
        min_score=0.70,
        min_margin=0.06,
    ) == DB_LABEL


def test_documentation_query_remains_on_documentation_route():
    scores = {DB_LABEL: 0.741, PDF_LABEL: 0.828, "vague": 0.611}

    assert select_confident_route(
        scores,
        min_score=0.70,
        min_margin=0.06,
    ) == PDF_LABEL


def test_close_source_scores_do_not_force_a_route():
    scores = {DB_LABEL: 0.78, PDF_LABEL: 0.75, "vague": 0.40}

    assert select_confident_route(
        scores,
        min_score=0.70,
        min_margin=0.06,
    ) is None


def test_vague_winner_does_not_force_db_or_documentation():
    scores = {DB_LABEL: 0.69, PDF_LABEL: 0.68, "vague": 0.80}

    assert select_confident_route(
        scores,
        min_score=0.70,
        min_margin=0.06,
    ) is None


def test_medium_confidence_wide_margin_requires_semantic_adjudication():
    policy = assess_route_evidence(
        {DB_LABEL: 0.823, PDF_LABEL: 0.737, "vague": 0.601},
        candidate_min_score=0.58,
        auto_accept_score=0.90,
        min_margin=0.06,
    )

    assert policy.route is None
    assert policy.needs_adjudication is True
    assert policy.clarify_if_unresolved is True
    assert policy.reason == "medium_confidence_embedding"


def test_high_confidence_well_separated_embedding_remains_zero_token():
    policy = assess_route_evidence(
        {DB_LABEL: 0.94, PDF_LABEL: 0.72, "vague": 0.55},
        candidate_min_score=0.58,
        auto_accept_score=0.90,
        min_margin=0.06,
    )

    assert policy.route == DB_LABEL
    assert policy.needs_adjudication is False
    assert policy.clarify_if_unresolved is False


def test_high_scores_without_source_separation_require_adjudication():
    policy = assess_route_evidence(
        {DB_LABEL: 0.93, PDF_LABEL: 0.91, "vague": 0.40},
        candidate_min_score=0.58,
        auto_accept_score=0.90,
        min_margin=0.06,
    )

    assert policy.route is None
    assert policy.needs_adjudication is True
    assert policy.reason == "insufficient_source_separation"
