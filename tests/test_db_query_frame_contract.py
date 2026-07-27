from pipeline.critic_validator import CriticValidator
from pipeline.query_frame import reduce_frame_v2
from pipeline.semantic_contract import _unresolved_metric_issues
from agents.verifier import _check_top_results


class DummyRegistry:
    def get_business_terms(self):
        return {}


def test_rank_one_accepts_top_one_ordered_sql():
    sql = (
        "SELECT TOP 1 [Product Name], SUM([Invoice Qty]) AS TotalQuantitySold "
        "FROM v_invoicedetail "
        "WHERE [Invoice Date] >= DATEFROMPARTS(2026, 4, 1) "
        "AND [Invoice Date] < DATEFROMPARTS(2026, 5, 1) "
        "GROUP BY [Product Name] "
        "ORDER BY TotalQuantitySold DESC"
    )
    warnings = CriticValidator(DummyRegistry())._check_query_frame_alignment(
        sql,
        {
            "intent": "product_ranking",
            "metric_family": "quantity",
            "dimension": "product",
            "period_keyword": "EXPLICIT_M4_2026",
            "rank_position": 1,
            "sort": "desc",
        },
    )

    assert not [w for w in warnings if w.category == "frame_alignment"]


def test_metric_family_shift_clears_incompatible_inherited_metric():
    result = reduce_frame_v2(
        previous_frame={
            "intent": "profit",
            "metric": "profit",
            "metric_family": "financial",
            "period_keyword": "EXPLICIT_M4_2026",
            "result_scope": "prior_result",
        },
        proposed_frame={
            "intent": "product_ranking",
            "metric_family": "quantity",
            "dimension": "product",
            "limit": 1,
            "rank_position": 1,
            "sort": "desc",
        },
        current_query="what is the highest sold product in that",
        confidence=0.8,
        top_entity=None,
        prior_rows=[{"TotalProfit": "1049634.10"}],
        transition_hint={
            "dependency": "reference",
            "explicit_slots": [
                "dimension",
                "intent",
                "limit",
                "metric_family",
                "rank_position",
                "sort",
            ],
            "references": [{"kind": "prior_result"}],
        },
    )

    assert result["frame"]["metric_family"] == "quantity"
    assert result["frame"]["dimension"] == "product"
    assert result["frame"].get("period_keyword") == "EXPLICIT_M4_2026"
    assert "metric" not in result["frame"]


def test_unresolved_financial_metric_is_not_approximated():
    issues = _unresolved_metric_issues(
        {"metric": "profit", "metric_family": "financial"},
        DummyRegistry(),
    )

    assert issues
    assert "Do not approximate" in issues[0]


def test_defined_financial_metric_is_allowed():
    issues = _unresolved_metric_issues(
        {"metric": "discount", "metric_family": "financial"},
        DummyRegistry(),
    )

    assert issues == []


def test_grouped_aggregation_is_not_shape_warning_when_sql_groups():
    sql = (
        "SELECT [Customer Name], SUM([Net Total]) AS TotalSales "
        "FROM V_InvoiceHeader GROUP BY [Customer Name]"
    )
    warnings = CriticValidator(DummyRegistry())._check_result_shape(
        sql,
        "how much sales by customer",
        [{"Customer Name": "A", "TotalSales": 10}] * 8,
        8,
        "db_query",
        ["Customer Name", "TotalSales"],
    )

    assert not [w for w in warnings if w.category == "result_shape"]


def test_verifier_accepts_window_rank_shape_without_top():
    sql = (
        "WITH RankedProducts AS ("
        "SELECT [Product Name], SUM([Invoice Qty]) AS TotalQuantitySold, "
        "ROW_NUMBER() OVER (ORDER BY SUM([Invoice Qty]) DESC) AS rn "
        "FROM v_invoicedetail GROUP BY [Product Name]) "
        "SELECT [Product Name], TotalQuantitySold FROM RankedProducts WHERE rn = 1"
    )

    issues = _check_top_results(
        [{"Product Name": "A", "TotalQuantitySold": 10}],
        "what is the highest sold product",
        ["Product Name", "TotalQuantitySold"],
        sql,
        {"intent": "product_ranking", "rank_position": 1, "sort": "desc"},
    )

    assert issues == []
