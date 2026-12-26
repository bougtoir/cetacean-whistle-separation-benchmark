import json
import re
import shutil
from pathlib import Path
from docx import Document

ROOT = Path(__file__).resolve().parents[1]
MS_DIR = ROOT / "manuscript"
RES_DIR = ROOT / "results"


def _docx_text(path: Path) -> str:
    doc = Document(path)
    parts = [p.text for p in doc.paragraphs]
    for tbl in doc.tables:
        for row in tbl.rows:
            for cell in row.cells:
                parts.append(cell.text)
    return "\n".join(parts)


def test_canonical_numbers_and_manuscript_artifacts_exist():
    assert (RES_DIR / "manuscript_canonical_numbers.json").exists()
    assert (RES_DIR / "manuscript_build_audit.json").exists()
    required_files = [
        "manuscript.docx",
        "title_page.docx",
        "cover_letter.docx",
        "highlights_and_keywords.docx",
        "declarations_and_statements.docx",
        "supplement.docx",
    ]
    if shutil.which("soffice"):
        required_files.extend(["manuscript_preview.pdf", "supplement_preview.pdf"])
    for fname in required_files:
        p = MS_DIR / fname
        assert p.exists() and p.stat().st_size > 1000, f"Missing or tiny artifact: {p}"
    for i in range(1, 6):
        fp = MS_DIR / "figures" / f"Figure{i}.png"
        assert fp.exists() and fp.stat().st_size > 20000, f"Missing figure: {fp}"


def test_build_audit_structure_abstract_and_highlights():
    audit = json.loads((RES_DIR / "manuscript_build_audit.json").read_text(encoding="utf-8"))
    assert audit["figure_first_appearance_order"] == [1, 2, 3, 4, 5]
    assert audit["table_first_appearance_order"] == [1, 2, 3, 4]
    assert audit["n_omml_equations"] == 5
    assert audit["highlights_all_le_85"] is True
    assert len(audit["highlights_char_lengths"]) == 5
    assert all(x <= 85 for x in audit["highlights_char_lengths"])
    assert 220 <= audit["abstract_word_count"] <= 248
    assert audit["n_references"] == 26
    assert "Holm1979" in audit["reference_ids_in_order"]
    assert "Roch2011" in audit["reference_ids_in_order"]
    assert "DCLDE2011_Dataset" in audit["reference_ids_in_order"]
    assert "Azores2026_Dataset" in audit["reference_ids_in_order"]
    assert "Benjamini1995" not in audit["reference_ids_in_order"]


def test_manuscript_semantic_and_numeric_consistency():
    txt = _docx_text(MS_DIR / "manuscript.docx")
    # Zero unexpanded citation templates or HTML entities
    assert "{ct.cite(" not in txt
    assert "&#x" not in txt
    assert "&amp;" not in txt
    # Forbidden overclaims, inaccurate legacy wording, and internal notes
    low = txt.lower()
    for bad in [
        "16 khz bandlimited",
        "bandlimited to 16 khz",
        "pink noise",
        "pending author institutional",
        "author institutional full-text",
        "jin et al.",
    ]:
        assert bad not in low, f"Forbidden string found in manuscript: {bad}"
    # Verified whistle-free background and confirmed false positives may only appear negated
    for phrase in ["verified whistle-free background", "confirmed false positives"]:
        for m in re.finditer(re.escape(phrase), low):
            ctx = low[max(0, m.start() - 45) : m.start()]
            assert any(neg in ctx for neg in ["never", "not", "cannot", "rather than"]), (
                f"Unnegated phrase '{phrase}': {ctx}"
            )

    # Required canonical numbers and corrected technical descriptions
    for req in [
        "0.5–7.5 kHz",
        "54-cell",
        "1,620",
        "n = 360",
        "+14.46",
        "+0.72",
        "86.5%",
        "-0.393",
        "+0.169",
        "-0.668",
        "-8.311",
        "+0.0280",
        "0.207",
        "+0.0157",
        "607",
        "214.24",
        "0.15 s",
        "Møhl",
        "Le Roux",
        "ChatGPT",
        "Devin",
    ]:
        assert req in txt, f"Required canonical string missing: {req}"


def test_cover_letter_and_declarations():
    cl = _docx_text(MS_DIR / "cover_letter.docx")
    assert "Applied Acoustics" in cl
    assert "I submit" in cl or "I confirm" in cl
    assert "JASA" not in cl
    assert "16 kHz bandlimited" not in cl.lower()
    decl = _docx_text(MS_DIR / "declarations_and_statements.docx")
    assert "ChatGPT" in decl and "Devin" in decl
    assert "not authors" in decl.lower() or "not an author" in decl.lower()


def test_no_hardcoded_bandwidth_values_in_gate2e1_runner():
    runner = (ROOT / "scripts" / "run_gate2e_1_benchmark.py").read_text(encoding="utf-8")
    assert "-1.235" not in runner
    assert "-5.915" not in runner
    assert "-1.449" not in runner
    assert "gate2e_benchmark_summary.json" in runner


def test_verified_references_no_html_entities():
    refs = json.loads((RES_DIR / "verified_references.json").read_text(encoding="utf-8"))
    raw = json.dumps(refs, ensure_ascii=False)
    assert "&#x" not in raw
    by_id = {r["reference_id"]: r for r in refs}
    assert "Møhl, Bertel" in by_id["Madsen2002"]["full_author_list"]
    assert "Le Roux, Jonathan" in by_id["LeRoux2019"]["full_author_list"]
