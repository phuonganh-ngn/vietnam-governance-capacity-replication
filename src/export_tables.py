"""Publish manuscript tables and selected numerical outputs for direct download."""

from __future__ import annotations

import argparse
from pathlib import Path
import re

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "outputs/manuscript_tables"
TABLE_NUMBERS = {
    "tab:measurement": "1",
    "tab:representation": "2",
    "tab:structure": "3",
    "tab:alignment": "4",
    "tab:incremental": "5",
    "tab:s1": "S1",
    "tab:s2structure": "S2",
    "tab:s3profiles": "S3",
    "tab:s4robustness": "S4",
    "tab:s5province": "S5",
    "tab:s6sensitivity": "S6",
    "tab:s7pairs": "S7",
}


def plain(text: str) -> str:
    """Convert the limited formatting used in the manuscript's table cells."""
    text = re.sub(r"\\(?:ref|citep|citet)\{([^{}]*)\}", r"\1", text)
    wrappers = r"\\(?:textit|textbf|emph|widehat|mathrm|text|operatorname)\{([^{}]*)\}"
    while re.search(wrappers, text):
        text = re.sub(wrappers, r"\1", text)
    for command, value in {
        r"\rho": "ρ",
        r"\alpha": "α",
        r"\beta": "β",
        r"\varepsilon": "ε",
        r"\Delta": "Δ",
        r"\times": "×",
        r"\pm": "±",
        r"\ln": "ln",
        r"\%": "%",
        r"\&": "&",
        r"\_": "_",
        r"\,": " ",
        r"\ ": " ",
    }.items():
        text = text.replace(command, value)
    text = re.sub(r"\\[A-Za-z]+\*?", "", text)
    text = text.replace("$", "").replace("{", "").replace("}", "").replace("~", " ")
    return " ".join(text.split())


def rows(text: str, repeat_spans: bool = False) -> list[list[str]]:
    text = re.sub(r"\\cmidrule(?:\([^)]*\))?\{[^}]*\}", "", text)
    text = re.sub(r"\\(?:toprule|midrule|bottomrule|hline)\b", "", text)
    result = []
    for raw in re.split(r"\\\\(?:\[[^]]*\])?", text):
        if not raw.strip():
            continue
        cells = []
        for cell in re.split(r"(?<!\\)&", raw):
            cell = cell.strip()
            span = re.fullmatch(r"\\multicolumn\{(\d+)\}\{[^}]*\}\{(.*)\}", cell, re.S)
            if span:
                value = plain(span[2])
                cells.extend(
                    [value] * int(span[1])
                    if repeat_spans
                    else [value] + [""] * (int(span[1]) - 1)
                )
            else:
                cells.append(plain(cell))
        result.append(cells)
    return result


def dataframe(header: str, body: str) -> pd.DataFrame:
    headers, values = rows(header, repeat_spans=True), rows(body)
    width = max(len(row) for row in headers)
    columns = []
    for index in range(width):
        pieces = [row[index] for row in headers if index < len(row) and row[index]]
        columns.append(" ".join(pieces) or f"Column {index + 1}")
    if any(len(row) != width for row in values):
        raise ValueError(f"Table row width differs from its header: {columns}")
    if len(set(columns)) != len(columns):
        raise ValueError(f"Ambiguous column names: {columns}")
    return pd.DataFrame(values, columns=columns)


def manuscript_tables(
    path: Path,
) -> tuple[list[str], list[tuple[str, str, pd.DataFrame]], list[dict]]:
    text = path.read_text(encoding="utf-8-sig")
    pattern = r"\\begin\{(table|longtable)\}(?:\[[^]]*\])?(.*?)\\end\{\1\}"
    blocks, panels, notes = [], [], []
    for match in re.finditer(pattern, text, re.S):
        kind, body = match[1], match[2]
        label = re.search(r"\\label\{([^}]+)\}", body)
        if not label or label[1] not in TABLE_NUMBERS:
            continue
        number = TABLE_NUMBERS[label[1]]
        title = plain(re.search(r"\\caption\{([^}]+)\}", body)[1])
        blocks.append(match[0])
        if kind == "longtable":
            header = body.split(r"\toprule", 1)[1].split(r"\midrule", 1)[0]
            parts = [(header, body.split(r"\endlastfoot", 1)[1])]
        else:
            parts = []
            for table in re.finditer(
                r"\\begin\{tabular\}.*?\\toprule(.*?)\\end\{tabular\}", body, re.S
            ):
                header, values = table[1].split(r"\midrule", 1)
                parts.append((header, values))
        if not parts:
            raise ValueError(f"No rows found for Table {number}")
        for index, (header, values) in enumerate(parts):
            suffix = "" if len(parts) == 1 else "_" + chr(ord("A") + index)
            panels.append((f"Table_{number}{suffix}", title, dataframe(header, values)))
        for note in re.finditer(r"\\textit\{Note:\}(.*?)\\end\{minipage\}", body, re.S):
            notes.append({"Table": number, "Note": plain(note[1])})
    if len(blocks) != len(TABLE_NUMBERS):
        raise ValueError("Expected all five main tables and seven supplementary tables")
    return blocks, panels, notes


def export(manuscript: Path) -> None:
    blocks, panels, notes = manuscript_tables(manuscript)
    target = DESTINATION
    target.mkdir(parents=True, exist_ok=True)
    (target / "tables.tex").write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    contents = []
    with pd.ExcelWriter(target / "manuscript_tables.xlsx", engine="openpyxl") as writer:
        for name, title, frame in panels:
            frame.to_csv(target / f"{name}.csv", index=False, encoding="utf-8-sig")
            frame.to_excel(writer, sheet_name=name, index=False)
            contents.append({"Table/panel": name, "Title": title, "CSV": f"{name}.csv"})
        pd.DataFrame(contents).to_excel(writer, sheet_name="Contents", index=False)
        pd.DataFrame(notes).to_excel(writer, sheet_name="Notes", index=False)
        for sheet in writer.book.worksheets:
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            for column in sheet.columns:
                sheet.column_dimensions[column[0].column_letter].width = min(
                    65, max(12, max(len(str(cell.value or "")) for cell in column) + 2)
                )
    print(
        f"Exported {len(blocks)} manuscript tables ({len(panels)} panels) in outputs/manuscript_tables/."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manuscript", type=Path, default=DESTINATION / "tables.tex")
    args = parser.parse_args()
    export(args.manuscript.resolve())


if __name__ == "__main__":
    main()
