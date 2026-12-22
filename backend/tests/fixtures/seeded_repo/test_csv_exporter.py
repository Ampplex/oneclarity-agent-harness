from csv_exporter import export_csv


def test_export_csv_keeps_all_rows():
    headers = ["id", "name"]
    rows = [["1", "Alice"], ["2", "Bob"], ["3", "Charlie"]]
    output = export_csv(headers, rows)
    lines = output.strip().splitlines()
    assert len(lines) == 4
    assert lines[-1] == "3,Charlie"
