import pandas as pd
import pytest

from src.model_patterns.expected_points.reporting import get_result_stats, summarize_eval_results
from src.sports.football.expected_points_schemas import PickResultsData


@pytest.mark.parametrize("rows", [[], [
    {"spread_win": None, "total_win": None, "spread_lock": 1, "total_lock": 0},
]])
def test_undecided_records_have_null_win_rates(rows, capsys):
    stats = get_result_stats(rows, verbose=True)
    for market in ("spread", "total"):
        assert stats[f"{market}_win_pct"] is None
        assert stats[f"{market}_lock_win_pct"] is None
    assert stats["predicted_games"] == len(rows)
    assert '"spread_win_pct":null' in PickResultsData(**stats).model_dump_json()
    assert "N/A (no decided picks)" in capsys.readouterr().out


def test_losing_record_is_zero_percent_and_pushes_do_not_change_denominator():
    rows = [
        {"spread_win": 0, "total_win": 1, "spread_lock": 1, "total_lock": 1},
        {"spread_win": None, "total_win": None, "spread_lock": 1, "total_lock": 1},
    ]
    stats = get_result_stats(rows)
    assert stats["spread_win_pct"] == 0
    assert stats["spread_lock_win_pct"] == 0
    assert stats["total_win_pct"] == 100
    assert stats["total_pushes"] == 1


def test_evaluation_summary_uses_null_for_all_pushes():
    result = summarize_eval_results(pd.DataFrame({"spread_win": [None], "total_win": [None]}))
    assert result == {"spread_win_pct": None, "total_win_pct": None}
