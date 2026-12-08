

def test_table_windows_split_between_rows_and_repeat_header():
    from labellens.index.chunking import table_windows, count_tokens
    rows = [["eGFR", "Max daily dose"]] + [[f"{30 + i}-{40 + i}", f"{1000 + i} mg"] for i in range(80)]
    ws = table_windows(rows, max_tokens=64)
    assert len(ws) > 1
    for w in ws:
        lines = w.split("\n")
        assert lines[0] == "| eGFR | Max daily dose |" and lines[1].startswith("|---")
        assert all(l.startswith("| ") and l.endswith(" |") for l in lines if not l.startswith("|---"))   # no row cut in half
        assert count_tokens(w) <= 64
    body = [l for w in ws for l in w.split("\n")[2:]]
    assert len(body) == 80   # every row survives exactly once
    assert table_windows([]) == []
