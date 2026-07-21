from engine.research.benchmark import benchmark_positions, run_benchmark, run_tool_benchmark


def test_benchmark_positions_are_named_and_stable() -> None:
    positions = benchmark_positions()

    assert [position.name for position in positions] == [
        "start",
        "mate_in_one",
        "queen_capture",
        "passed_pawns",
    ]
    assert positions[0].fen.endswith(" w KQkq - 0 1")


def test_run_benchmark_returns_deterministic_snapshot() -> None:
    rows = run_benchmark(depth=1)

    assert rows == [
        "start|best=a3|score=0|plies=1",
        "mate_in_one|best=Qe8#|score=100000|plies=1",
        "queen_capture|best=Qxd4|score=900|plies=1",
        "passed_pawns|best=a3|score=255|plies=1",
    ]


def test_run_tool_benchmark_returns_backend_snapshot() -> None:
    rows = run_tool_benchmark(depth=1)

    assert rows == [
        "start|call=<tool>eval depth=1</tool>|result=score: +0.00 pawns from white POV, requested_depth=8, searched_plies=3",
        "start|call=<tool>best_move depth=1</tool>|result=best: a3, requested_depth=8, searched_plies=3",
        "mate_in_one|call=<tool>eval depth=1</tool>|result=score: mate for white, requested_depth=8, searched_plies=3",
        "mate_in_one|call=<tool>best_move depth=1</tool>|result=best: Qf6+, requested_depth=8, searched_plies=3",
        "queen_capture|call=<tool>eval depth=1</tool>|result=score: +9.00 pawns from white POV, requested_depth=8, searched_plies=3",
        "queen_capture|call=<tool>best_move depth=1</tool>|result=best: Qxd4, requested_depth=8, searched_plies=3",
        "passed_pawns|call=<tool>eval depth=1</tool>|result=score: +2.70 pawns from white POV, requested_depth=8, searched_plies=3",
        "passed_pawns|call=<tool>best_move depth=1</tool>|result=best: a4, requested_depth=8, searched_plies=3",
    ]
