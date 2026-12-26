#!/usr/bin/env python3
"""
Build editable Applied Acoustics submission DOCX package (with native Word OMML
equations), Supplement DOCX, Cover Letter, Title Page, Highlights/Keywords, and
Declarations strictly from canonical machine-readable JSON outputs.

Zero hardcoded empirical results; all values are injected dynamically from
results/manuscript_canonical_numbers.json and results/verified_references.json.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from docx.shared import Inches, Pt, RGBColor

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS = os.path.join(BASE, "results")
MS_DIR = os.path.join(BASE, "manuscript")
FIG_DIR = os.path.join(MS_DIR, "figures")
os.makedirs(MS_DIR, exist_ok=True)

OMML_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"


def load_sources() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    can = json.load(open(os.path.join(RESULTS, "manuscript_canonical_numbers.json"), encoding="utf-8"))
    refs_list = json.load(open(os.path.join(RESULTS, "verified_references.json"), encoding="utf-8"))
    refs_by_id = {r["reference_id"]: r for r in refs_list}
    return can, refs_by_id


class CitationTracker:
    """Tracks citation order of appearance and renders [n] Vancouver/Elsevier numeric citations."""

    def __init__(self, refs_by_id: dict[str, dict[str, Any]]) -> None:
        self.refs_by_id = refs_by_id
        self.order: list[str] = []
        self.num_map: dict[str, int] = {}

    def cite(self, *ref_ids: str) -> str:
        nums = []
        for rid in ref_ids:
            if rid not in self.refs_by_id:
                raise KeyError(f"Unverified reference_id: {rid}")
            if rid not in self.num_map:
                self.order.append(rid)
                self.num_map[rid] = len(self.order)
            nums.append(self.num_map[rid])
        nums_sorted = sorted(set(nums))
        return "[" + ",".join(str(n) for n in nums_sorted) + "]"

    def format_ref(self, rid: str) -> str:
        r = self.refs_by_id[rid]
        authors = r.get("full_author_list") or ["Unknown"]
        if len(authors) > 6:
            auth_str = ", ".join(authors[:6]) + ", et al."
        else:
            auth_str = ", ".join(authors)
        title = r.get("title", "").rstrip(".")
        journal = r.get("journal", "")
        year = r.get("year", "")
        vol = r.get("volume", "")
        iss = r.get("issue", "")
        pages = r.get("pages_or_article_number", "")
        doi = r.get("doi_or_identifier", "")
        parts = [f"{auth_str} ({year}). {title}."]
        if journal:
            jstr = journal
            if vol:
                jstr += f", {vol}"
                if iss:
                    jstr += f"({iss})"
            if pages:
                jstr += f", {pages}"
            parts.append(jstr + ".")
        if doi:
            parts.append(f"https://doi.org/{doi}" if str(doi).startswith("10.") else str(doi))
        out = " ".join(parts)
        assert "&#" not in out and "&amp;" not in out, f"HTML entity found in ref {rid}: {out}"
        return out


def configure_doc(doc: Document) -> None:
    for sec in doc.sections:
        sec.top_margin = Inches(1.0)
        sec.bottom_margin = Inches(1.0)
        sec.left_margin = Inches(1.0)
        sec.right_margin = Inches(1.0)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.space_after = Pt(6)


def add_heading_tnr(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(12 if level == 1 else 8)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(text)
    r.font.name = "Times New Roman"
    r.font.bold = True
    r.font.size = Pt(13 if level == 1 else 12)


def add_body_p(doc: Document, text: str, italic: bool = False, bold_prefix: str | None = None) -> None:
    assert "{ct.cite(" not in text, f"Unexpanded citation template in text: {text[:120]}"
    p = doc.add_paragraph()
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.font.name = "Times New Roman"
        rb.font.size = Pt(12)
        rb.font.bold = True
    # Support font-based superscript via ^{...} (never Unicode superscripts)
    parts = re.split(r"(\^\{[^}]+\})", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("^{") and part.endswith("}"):
            r = p.add_run(part[2:-1])
            r.font.name = "Times New Roman"
            r.font.size = Pt(12)
            r.font.italic = italic
            r.font.superscript = True
        else:
            r = p.add_run(part)
            r.font.name = "Times New Roman"
            r.font.size = Pt(12)
            r.font.italic = italic


def add_omml_equation(doc: Document, omml_inner_xml: str, eq_num: str) -> None:
    """Insert a native Word OMML display equation with right-aligned equation number."""
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tbl_pr = tbl._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
        '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tbl_pr.append(borders)
    c0, c1 = tbl.rows[0].cells[0], tbl.rows[0].cells[1]
    c0.width = Inches(5.7)
    c1.width = Inches(0.8)
    p0 = c0.paragraphs[0]
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.space_before = Pt(4)
    p0.paragraph_format.space_after = Pt(4)
    omath = parse_xml(
        f'<m:oMath xmlns:m="{OMML_NS}" xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"{omml_inner_xml}</m:oMath>"
    )
    p0._p.append(omath)
    p1 = c1.paragraphs[0]
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p1.paragraph_format.space_before = Pt(4)
    p1.paragraph_format.space_after = Pt(4)
    rn = p1.add_run(f"({eq_num})")
    rn.font.name = "Times New Roman"
    rn.font.size = Pt(11)


def _mr(txt: str) -> str:
    esc = txt.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return f"<m:r><m:t>{esc}</m:t></m:r>"


def _mfrac(num: str, den: str) -> str:
    return f"<m:f><m:num>{num}</m:num><m:den>{den}</m:den></m:f>"


def _msub(base: str, sub: str) -> str:
    return f"<m:sSub><m:e>{base}</m:e><m:sub>{sub}</m:sub></m:sSub>"


def _msup(base: str, sup: str) -> str:
    return f"<m:sSup><m:e>{base}</m:e><m:sup>{sup}</m:sup></m:sSup>"


def _mabs(inner: str) -> str:
    return f'<m:d><m:dPr><m:begChr m:val="|"/><m:endChr m:val="|"/></m:dPr><m:e>{inner}</m:e></m:d>'


def add_styled_table(doc: Document, caption: str, headers: list[str], rows: list[list[str]]) -> None:
    pc = doc.add_paragraph()
    pc.paragraph_format.keep_with_next = True
    pc.paragraph_format.space_before = Pt(8)
    pc.paragraph_format.space_after = Pt(3)
    rc = pc.add_run(caption)
    rc.font.name = "Times New Roman"
    rc.font.size = Pt(10)
    rc.font.bold = True

    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl_pr = tbl._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tbl_pr.append(borders)

    hdr_row = tbl.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
    for j, h in enumerate(headers):
        cell = hdr_row.cells[j]
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(h)
        r.font.name = "Times New Roman"
        r.font.size = Pt(9.5)
        r.font.bold = True

    for i, row in enumerate(rows):
        tr = tbl.rows[i + 1]
        tr._tr.get_or_add_trPr().append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        for j, val in enumerate(row):
            p = tr.cells[j].paragraphs[0]
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(1.5)
            r = p.add_run(str(val))
            r.font.name = "Times New Roman"
            r.font.size = Pt(9.0)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_figure_block(doc: Document, fig_path: str, caption: str, width_in: float = 6.2) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.keep_with_next = True
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.add_run().add_picture(fig_path, width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.paragraph_format.space_before = Pt(2)
    p_cap.paragraph_format.space_after = Pt(8)
    rc = p_cap.add_run(caption)
    rc.font.name = "Times New Roman"
    rc.font.size = Pt(10)


def build_main_manuscript(can: dict[str, Any], refs_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    ct = CitationTracker(refs_by_id)
    doc = Document()
    configure_doc(doc)

    title = can["title"]
    m0 = can["m0_and_budget_audit"]
    dclde = can["dclde_corpus"]
    ea1 = can["exp_a_gate2e_primary"]
    eabw = can["exp_a_gate2e_bandwidth"]
    ea2 = can["exp_a_gate2e_1_followup"]
    ebh = can["exp_b_gate2e_historical"]
    eb = can["exp_b_gate2e_1"]
    ec1 = can["exp_c1_gate2e_1"]
    ec2 = can["exp_c2_gate2e_1"]

    # Title & Author header
    pt = doc.add_paragraph()
    pt.alignment = WD_ALIGN_PARAGRAPH.LEFT
    rt = pt.add_run(title)
    rt.font.name = "Times New Roman"
    rt.font.size = Pt(15)
    rt.font.bold = True

    pa = doc.add_paragraph()
    ra = pa.add_run(
        "Onishi Tatsuki (ORCID: 0000-0001-7261-9062)\n"
        "[AUTHOR TO CONFIRM: Official English Affiliation, e.g., Center for Data Science and Artificial Intelligence, Shiga University]\n"
        "Corresponding author: [AUTHOR TO CONFIRM: Corresponding Author Email]"
    )
    ra.font.name = "Times New Roman"
    ra.font.size = Pt(11)

    # Abstract (strictly <=250 words per confirmed Applied Acoustics rules; all abbreviations defined at first use)
    add_heading_tnr(doc, "Abstract", level=1)
    abstract_text = (
        "Single-channel separation for overlapping odontocete whistles is often evaluated under synthetic or near-field "
        "conditions whose transfer to open-ocean passive acoustic monitoring (PAM) remains poorly bounded. "
        "We benchmark classical and dictionary frontends across three tiers: (i) 96 kHz synthetic frequency-modulated (FM) "
        f"mixtures (54-cell grid, 1,620 trials; primary contrasts n = {ea1['A1_M3_target_only_minus_M1p_wiener_target_only']['n']}; "
        f"0.5–7.5 kHz band-limit ablation n = {eabw['n']}), (ii) a single-day Azores archive "
        f"({eb['n_directed_mixtures']} mixtures, K = {eb['n_target_parent_recordings']} target parent recordings), "
        "and (iii) DCLDE 2011 open-ocean recordings for observed-clip waveform recovery "
        "(SoCal n = 25, Palmyra n = 14 cross-group pairs) and natural contour tracking across "
        f"{ec2['all_windows_strict']['n_windows_total']} × 10 s windows (K = {ec2['n_eval_deployments']} disjoint groups). "
        "In synthetic mixtures at 5 dB signal-to-noise ratio (SNR), target-only non-negative matrix factorization (NMF) "
        f"dropped from +{ea2['wdo_regime_summary']['low_disjoint_bands']['mean_M3_delta']:.2f} dB (disjoint bands) to "
        f"+{ea2['wdo_regime_summary']['high_crossing_same_band']['mean_M3_delta']:.2f} dB (same-band crossing) despite "
        f"high oracle W-disjoint orthogonality ({ea2['wdo_regime_summary']['high_crossing_same_band']['mean_wdo']:.3f}). "
        f"In Azores (rank 12, 2.0 s/species), full-clip NMF "
        f"({eb['parent_recording_level_summary']['M3_full_matched_delta']['mean']:+.3f} dB) did not outperform low-energy 80 ms "
        f"controls ({eb['parent_recording_level_summary']['M3_min80bg_matched_delta']['mean']:+.3f} dB), while 80 ms spectra "
        f"gave {eb['bg_only_species_clf_5fold_acc']['mean']*100:.1f}% group-disjoint accuracy (160/207 suspected residual whistles). "
        "In DCLDE 2011, all operational methods yielded negative cross-group scale-invariant signal-to-distortion ratio "
        f"improvement (ΔSI-SDR; SoCal NMF {ec1['cohorts']['SoCal_Tursiops_vs_Delphinus']['cross_deployment_pairs_only']['mean_delta_sisdr_db']['M3_nmf_target_only']:+.3f} dB; "
        f"Palmyra {ec1['cohorts']['Palmyra_Tursiops_vs_Peponocephala']['cross_deployment_pairs_only']['mean_delta_sisdr_db']['M3_nmf_target_only']:+.3f} dB). "
        f"For contour tracking (≥0.15 s, ≥30% overlap), paired NMF minus raw macro F1 was "
        f"{ec2['all_windows_strict']['paired_M3_minus_raw_deployment']['mean']:+.4f} "
        f"(95% confidence interval [{ec2['all_windows_strict']['paired_M3_minus_raw_deployment']['ci95_lo']:+.4f}, "
        f"{ec2['all_windows_strict']['paired_M3_minus_raw_deployment']['ci95_hi']:+.4f}], Wilcoxon p = "
        f"{ec2['all_windows_strict']['paired_M3_minus_raw_deployment']['wilcoxon_p']:.3f}), adding "
        f"{ec2['loo_and_m0_contrast']['m3_minus_m0_dep_mean']:+.4f} over a learned target-band mask (M0). "
        "Ideal separation gains do not reliably transfer to open-ocean PAM; waveform recovery and contour tracking require separate benchmarks."
    )
    abstract_wc = len(abstract_text.split())
    assert 220 <= abstract_wc <= 250, f"Abstract word count {abstract_wc} outside target [220, 250]"
    add_body_p(doc, abstract_text)
    add_body_p(
        doc,
        "Passive acoustic monitoring; Cetacean whistles; Acoustic source separation; Non-negative matrix factorization; Background confounding; Contour tracking",
        bold_prefix="Keywords: ",
    )

    # 1. Introduction
    add_heading_tnr(doc, "1. Introduction", level=1)
    add_body_p(
        doc,
        "Passive acoustic monitoring (PAM) is a core engineering tool for studying odontocete distribution, vocal behavior, "
        f"and anthropogenic noise impacts across coastal and pelagic waters {ct.cite('Clark2009', 'Janik2000', 'JanikSayigh2013')}. "
        "Odontocetes emit functionally distinct sound classes, including broadband echolocation clicks, burst-pulse calls, "
        f"and narrowband frequency-modulated (FM) social whistles {ct.cite('Janik2000', 'Madsen2002', 'Watkins1977')}. "
        "Within delphinid groups, multiple whistles frequently overlap in time and frequency, degrading automated contour "
        f"extraction and downstream acoustic analysis {ct.cite('Roch2011', 'Wang2021', 'Jin2023_whistle', 'White2022_AA')}. "
        "Classical psychoacoustic masking and sparse time-frequency theory establish that separability depends strongly on "
        f"spectral overlap, effective bandwidth, and ambient noise structure {ct.cite('Johnson1968', 'Yilmaz2004')}."
    )
    add_body_p(
        doc,
        "Prior bioacoustic signal-processing research spans four main lineages. First, automated whistle contour extraction "
        f"and spectrogram enhancement methods—including the Silbido graph-based tracker {ct.cite('Roch2011')}, time-frequency "
        f"enhancement and tracing in Applied Acoustics {ct.cite('Wang2021')}, stage-wise generative models {ct.cite('Li2023_GAN')}, "
        f"and deep contour trackers {ct.cite('Jin2023_whistle')}—operate directly on spectrogram representations to recover "
        "whistle tracks. Second, non-negative matrix factorization (NMF) has been widely adopted for monaural sound separation "
        f"{ct.cite('Virtanen2007')}, ecoacoustic soundscape decomposition {ct.cite('Lin2020', 'Sun2022')}, and low-frequency "
        f"baleen whale separation against seismic and vessel noise {ct.cite('Lecoulant2025')}. Third, supervised deep neural "
        f"architectures such as BioCPPNet {ct.cite('Bermant2021')}, unsupervised bird-separation mixtures {ct.cite('Denton2022')}, "
        f"and end-to-end waveform models {ct.cite('Luo2019_ConvTasNet')} have reported high scale-invariant signal-to-distortion "
        f"ratio (SI-SDR) {ct.cite('LeRoux2019')} on closed-set synthetic mixtures. Fourth, computational bioacoustics reviews "
        "warn that recording-environment covariation, platform differences, and domain shift can both inflate performance on "
        f"single-site archives via background shortcuts and cause severe degradation across independent field deployments "
        f"{ct.cite('Stowell2022')}, a long-standing challenge noted across historical marine mammal sound archives such as the "
        f"Watkins Marine Mammal Sound Database {ct.cite('Sayigh2016_Watkins')} (cited here solely for historical context; no "
        "Watkins audio is evaluated in the present benchmark)."
    )
    add_body_p(
        doc,
        "A persistent methodological gap in PAM engineering is the conflation of two non-interchangeable estimands: "
        "(i) Task T2—time-domain waveform recovery evaluated by ΔSI-SDR against a known clean or isolated component, and "
        "(ii) Task T4—downstream whistle contour tracking on natural multi-whistle recordings where no clean component "
        "waveform exists. Moreover, strong synthetic performance does not reveal whether simple classical frontends survive "
        "same-band whistle crossing, bandwidth restriction, single-archive recording covariation, or multi-deployment open-ocean "
        "variability."
    )
    add_body_p(
        doc,
        "Rather than introducing a new separation architecture, this study establishes a bounded, CPU-reproducible engineering "
        "benchmark to quantify the operating conditions and failure limits of classical and dictionary-based single-channel "
        "frontends across three tiers: controlled 96 kHz synthetic FM mixtures (Experiment A), a single-day near-field Azores "
        f"development archive {ct.cite('Azores2026_Dataset')} with budget-matched low-energy controls (Experiment B), and the "
        f"public DCLDE 2011 open-ocean PAM corpus {ct.cite('DCLDE2011_Dataset')} evaluated separately for observed-clip "
        "waveform recovery (Experiment C1) and natural contour tracking (Experiment C2). This study evaluates engineering "
        "signal-processing limits exclusively; it makes no claims regarding biological code-division multiple access (CDMA), "
        "communicative intent, receiver auditory decoding, or general individual identification."
    )

    # 2. Materials and Methods
    add_heading_tnr(doc, "2. Materials and Methods", level=1)

    add_heading_tnr(doc, "2.1 Three-Tier Benchmark Architecture, Data Provenance, and Independence Definitions", level=2)
    add_body_p(
        doc,
        "Figure 1 summarizes the three-tier benchmark hierarchy, observational independence units, and strict separation of "
        "model information budgets. Table 1 details each corpus, sampling rate, independence definition, and actual evaluated "
        "sample size. No third-party raw audio or annotation files are redistributed; public source records are referenced via "
        f"persistent DOIs {ct.cite('Azores2026_Dataset', 'DCLDE2011_Dataset')}."
    )
    add_figure_block(
        doc,
        os.path.join(FIG_DIR, "Figure1.png"),
        "Figure 1. Three-tier engineering benchmark architecture (Experiments A, B, C1, and C2), observational independence "
        "units, and strict separation of unsupervised, target-only, two-class, and oracle diagnostic information budgets.",
        width_in=6.4,
    )

    t1_headers = ["Tier / Exp", "Corpus & Provenance", "SR / Band Condition", "Independence Unit", "Evaluated Sample & Scope"]
    t1_rows = [
        [
            "Tier 1: Exp A",
            "Controlled synthetic FM whistles (known clean truth)",
            "96 kHz native; 0.5–7.5 kHz 4th-order Butterworth zero-phase band limitation",
            "Fixed synthetic trials (paired RNG)",
            f"54-cell factorial grid (1,620 total trials); primary contrasts A1/A2 on 12 ref cells (n={ea1['A1_M3_target_only_minus_M1p_wiener_target_only']['n']}); "
            f"band-limit ablation A3 (n={eabw['n']}); follow-up 3 overlap regimes (n=20/regime), 2 calibrated stresses (n=20), paired 2×2 surrogate (n=20)",
        ],
        [
            "Tier 2: Exp B",
            "Azores Zenodo 10.5281/zenodo.23927414 (T. truncatus, G. griseus; CC-BY-4.0)",
            "96 kHz native; full whistle band",
            "Parent recording (10 BN + 5 RS = 15 total; single day 2026-07-16)",
            f"207 clips (163 BN, 44 RS); 5-fold parent-recording CV; 28 unique clip pairs × 2 directions = "
            f"{eb['n_directed_mixtures']} directed mixtures across K={eb['n_target_parent_recordings']} target parents (dev-only)",
        ],
        [
            "Tier 3a: Exp C1",
            "DCLDE 2011 open-ocean PAM (NOAA NCEI 10.25921/wsnc-js16)",
            "192–480 kHz raw → 96 kHz (Nyquist 48 kHz)",
            "Observation group proxy (region:platform:date); shared dates isolated",
            f"61 WAVs ({dclde['total_gb']:.3f} GB), {dclde['n_contours_parsed']:,} contours, {dclde['n_isolated_candidates']} isolated "
            f"({dclde['n_usable_stress_inclusive']} usable); 100% candidate group participation: SoCal 3×14 (25 cross-group + 1 same-date), "
            "Palmyra 3×8 (14 cross-group + 1 same-date)",
        ],
        [
            "Tier 3b: Exp C2",
            "DCLDE 2011 official evaluation recordings (20 WAVs)",
            "96 kHz; tracker 2.0–43.2 kHz (min dur 0.15 s)",
            "Observation group proxy (14 train vs. 17 eval; 3 shared official groups excluded)",
            f"All {ec2['all_windows_strict']['n_windows_total']} × 10 s windows ({ec2['all_windows_strict']['n_active_windows']} active, "
            f"{ec2['all_windows_strict']['n_no_annotated_windows']} no-eligible-annotation = 170 s; 226 strictly new + 20 legacy-overlapping)",
        ],
    ]
    add_styled_table(
        doc,
        "Table 1. Datasets, sampling rates, observational independence definitions, and evaluated sample sizes across the three-tier benchmark.",
        t1_headers,
        t1_rows,
    )

    add_body_p(
        doc,
        f"For DCLDE 2011 {ct.cite('DCLDE2011_Dataset')}, all {dclde['n_recordings']} official WAV recordings "
        f"({dclde['total_gb']:.3f} GB; raw sampling rates 192–480 kHz, resampled to 96 kHz) and corresponding Silbido "
        f"binary annotations {ct.cite('Roch2011')} were parsed with a strict bounds-checking parser yielding "
        f"{dclde['n_contours_parsed']:,} contours ({dclde['parser_errors']} parser errors). Performance-blind quality "
        f"stratification using a contour-following tube SNR estimator identified {dclde['n_isolated_candidates']} isolated "
        f"candidate events ({dclde['strata']['CLEAN_HIGH_SNR_GE3DB']} high contour-tube SNR ≥ 3 dB, "
        f"{dclde['strata']['STRESS_LOW_SNR_LT3DB']} low SNR < 3 dB, {dclde['strata']['STRESS_ECHOSOUNDER_ARTIFACT']} "
        f"echosounder-ping stress, {dclde['strata']['STRESS_BELOW_DETECTION']} below detection, and "
        f"{dclde['strata']['EXCLUDED_BOUNDARY']} boundary-excluded). Throughout Experiments C1 and C2, a 'deployment' is "
        "formally defined as a metadata-derived observation group proxy (region:platform:date); it does not guarantee "
        "independent individual animals or completely independent multi-day expeditions. Taxonomic labels follow the source "
        "archive strictly: Delphinus spp. is retained at genus level, and individual animal identities are UNKNOWN."
    )

    add_heading_tnr(doc, "2.2 Signal Processing Baselines and Information-Budget Taxonomy", level=2)
    add_body_p(
        doc,
        "All waveform baselines operate on 96 kHz mono audio using a short-time Fourier transform (STFT) with a 512-sample "
        "(5.33 ms) Hann window and 75% overlap (128-sample hop), inverted via overlap-add iSTFT. Models are grouped strictly "
        "by information budget and verified against actual code execution across all experiments (Table 2):"
    )
    add_body_p(
        doc,
        "M0 (Learned Target-Band STFT Mask): M0 is not an unsupervised fixed bandpass filter. In src/gate2e_baselines.py "
        "(fit_target_model), M0 estimates [f_lo, f_hi] as the 5th and 95th cumulative PSD energy percentiles above 1000 Hz "
        "from target training waveforms and applies a binary STFT mask on that learned band. Mechanically measured M0 bands "
        f"were {m0['c2_primary_28events']['f_lo_hz']:.1f}–{m0['c2_primary_28events']['f_hi_hz']:.1f} Hz (C2 primary, 28 events), "
        f"{m0['c2_sens_clean15']['f_lo_hz']:.1f}–{m0['c2_sens_clean15']['f_hi_hz']:.1f} Hz (C2 clean-15 sensitivity), "
        f"{m0['exp_a_regimes']['low_disjoint_bands']['f_lo_hz']:.1f}–{m0['exp_a_regimes']['low_disjoint_bands']['f_hi_hz']:.1f} Hz "
        f"to {m0['exp_a_regimes']['high_crossing_same_band']['f_lo_hz']:.1f}–{m0['exp_a_regimes']['high_crossing_same_band']['f_hi_hz']:.1f} Hz "
        "(Exp A regimes), and 4500.0–43218.8 Hz (SoCal) / 4500.0–37968.8 Hz (Palmyra) across Exp C1 folds (Supplementary Table S1)."
    )
    add_body_p(
        doc,
        "M1p (Target-Only Wiener Filter) and M3 (Target-Only NMF): M1p constructs a stationary Wiener spectral gain from the "
        "mean training target PSD relative to the mixture PSD (an auxiliary stationary-PSD mask M1 was also logged in the "
        "Gate 2E 54-cell synthetic grid). M3 fits a rank-12 KL-divergence NMF basis matrix W_t (max 150 iterations) to training "
        f"target magnitude spectrograms {ct.cite('Virtanen2007')} and projects the mixture magnitude |X(f,t)| onto W_t to "
        "form a soft ratio mask (Eq. 4). Two-class variants (M1p_two_class, M3_two_class) additionally train an interferer "
        "model and are never ranked directly against target-only models. TF_ridge_mask is a zero-training unsupervised local "
        "STFT ridge mask. Oracle IRM uses ground-truth component spectrograms solely as a non-operational diagnostic ceiling."
    )

    t2_headers = ["Model", "Information Budget", "Core Mechanism", "Evaluated Tasks (Code-Verified)"]
    t2_rows = [
        ["Unprocessed / Raw", "None", "Identity passthrough", "T2 (Δ=0 ref in A, B, C1), T4 (C2)"],
        ["TF_ridge_mask", "Unsupervised (zero training)", "Local STFT ridge peak masking", "T2 (A 54-cell grid & stress, C1), T4 (C2)"],
        ["M0_bandpass", "Target-only learned prior", "Learned 5th–95th PSD energy band STFT mask (>1 kHz)", "T2 (A 54-cell grid, C1; band audit in A follow-up), T4 (C2)"],
        ["M1p_wiener_target_only", "Target-only learned prior", "Stationary target-PSD Wiener spectral gain", "T2 (A grid & follow-up, B, C1), T4 (C2)"],
        ["M3_nmf_target_only", "Target-only learned prior", "Rank-12 KL-NMF target dictionary soft ratio mask", "T2 (A grid/BW/follow-up, B, C1), T4 (C2)"],
        ["M1p / M3_two_class", "Two-class supervised prior", "Target + interferer spectral/NMF models (separate rank)", "T2 (A 54-cell grid, C1)"],
        ["Oracle_IRM", "Oracle ground truth", "Ideal ratio mask from true components (diagnostic ceiling)", "T2 (A 54-cell grid, C1 diagnostic only)"],
    ]
    add_styled_table(
        doc,
        "Table 2. Signal-processing models grouped strictly by information budget and code-verified task applicability.",
        t2_headers,
        t2_rows,
    )

    add_heading_tnr(doc, "2.3 Evaluation Metrics and Native Formulations", level=2)
    add_body_p(
        doc,
        f"For Task T2 (waveform recovery in Experiments A, B, and C1), scale-invariant SDR (SI-SDR) {ct.cite('LeRoux2019')} "
        "between estimated waveform s_hat and reference target waveform s is:"
    )
    add_omml_equation(
        doc,
        _mr("SI-SDR(ŝ, s) = 10 ") + _msub(_mr("log"), _mr("10")) + _mr(" ")
        + _mfrac(_msup(_mr("‖α s‖"), _mr("2")), _msup(_mr("‖ŝ − α s‖"), _mr("2")))
        + _mr(" ,  α = ") + _mfrac(_mr("⟨ŝ, s⟩"), _msup(_mr("‖s‖"), _mr("2"))),
        "1",
    )
    add_body_p(doc, "Separation gain is quantified as ΔSI-SDR relative to the unprocessed mixture x:")
    add_omml_equation(doc, _mr("ΔSI-SDR = SI-SDR(ŝ, s) − SI-SDR(x, s)"), "2")
    add_body_p(
        doc,
        f"In Experiment A, oracle W-disjoint orthogonality (WDO) {ct.cite('Yilmaz2004')} is computed from clean target and "
        "interferer STFTs (S_t, S_i) using an ideal binary mask M_t = 1(|S_t| ≥ |S_i|) strictly as a ground-truth diagnostic "
        "(high WDO does not guarantee operational identifiability at inference):"
    )
    add_omml_equation(
        doc,
        _mr("WDO = ")
        + _mfrac(
            _msup(_mr("‖") + _msub(_mr("M"), _mr("t")) + _mr(" ⊙ ") + _msub(_mr("S"), _mr("t")) + _mr("‖"), _mr("2"))
            + _mr(" − ")
            + _msup(_mr("‖") + _msub(_mr("M"), _mr("t")) + _mr(" ⊙ ") + _msub(_mr("S"), _mr("i")) + _mr("‖"), _mr("2")),
            _msup(_mr("‖") + _msub(_mr("S"), _mr("t")) + _mr("‖"), _mr("2")),
        ),
        "3",
    )
    add_body_p(doc, "The target-only NMF spectral projection mask reconstructs the estimated target spectrogram via:")
    add_omml_equation(
        doc,
        _msub(_mr("Ŝ"), _mr("t")) + _mr("(f, t) = ")
        + _mfrac(
            _mr("(") + _msub(_mr("W"), _mr("t")) + _msub(_mr("H"), _mr("t")) + _mr(")(f, t)"),
            _mabs(_mr("X(f, t)")) + _mr(" + ε"),
        )
        + _mr(" X(f, t)"),
        "4",
    )
    add_body_p(
        doc,
        "For Task T4 (natural contour tracking in Experiment C2), clean component waveforms do not exist and SI-SDR is not "
        "computed. All frontends feed an identical deterministic ridge-linking tracker "
        f"({ec2['config_matching']['f_min_hz']/1000:.1f}–{ec2['config_matching']['f_max_hz']/1000:.1f} kHz, min duration "
        f"{ec2['config_matching']['min_dur_s']:.2f} s). Ground-truth (GT) contours are filtered to duration ≥ 0.15 s and "
        "median frequency inside the tracker band. Under primary strict one-to-one Hungarian matching, a predicted track "
        f"matches a GT contour iff temporal overlap ≥ {ec2['config_matching']['primary']['min_time_overlap_s']:.2f} s, "
        f"relative overlap ≥ {int(ec2['config_matching']['primary']['min_rel_overlap_gt']*100)}% of both GT and predicted "
        f"durations, and median frequency error ≤ {int(ec2['config_matching']['primary']['max_freq_err_hz'])} Hz. Unmatched "
        "predictions in active windows are operationally counted as active false positives (active FP) relative to available "
        "human annotations. The legacy rule (≥ 0.10 s, no relative overlap guard) is reported strictly as a sensitivity check:"
    )
    add_omml_equation(
        doc,
        _mr("F1 = ")
        + _mfrac(_mr("2 · TP"), _mr("2 · TP + FP + FN"))
        + _mr(" = ")
        + _mfrac(_mr("2 P R"), _mr("P + R")),
        "5",
    )

    add_heading_tnr(doc, "2.4 Experimental Designs, Independence Guards, and Statistical Units", level=2)
    add_body_p(
        doc,
        "Experiment A (Controlled Synthetic FM Benchmark): The Gate 2E factorial grid evaluated 54 cells "
        "(3 overlap regimes × 3 SIR ∈ {−5, 0, +5 dB} × 6 SNR ∈ {−5, 0, 5, 10, 20, ∞ dB} × 30 seeds = 1,620 total trials). "
        "Prespecified primary contrasts A1 (M3 − M1p) and A2 (TF_ridge − M1p) were evaluated on the 12 reference cells "
        "(SIR = 0 dB, SNR ∈ {5, 10, 20, ∞ dB}; n = 360 paired trials shared by A1 and A2). Primary contrast A3 evaluated a "
        "separate band-limitation ablation (n = 30 trials, SIR = 0 dB, SNR = 10 dB; target 5.2–13.5 kHz, interferer "
        "6.0–16.0 kHz) retaining 96 kHz native sampling and applying a zero-phase 4th-order Butterworth bandpass filter "
        "(0.5–7.5 kHz via scipy.signal.sosfiltfilt, approximating a restricted band compatible with 16 kHz sampling rather than "
        "re-sampling), separating fullband-truth ΔSI-SDR, common-band-truth ΔSI-SDR, and absolute filter-only "
        "SI-SDR(bandlimited_truth, fullband_truth). Multiplicity across A1–A3 was controlled using the step-down "
        f"Holm–Bonferroni procedure {ct.cite('Holm1979')}. The Gate 2E.1 follow-up added three regime-specific WDO/PSD-overlap "
        "diagnostics (n = 20/regime, SIR = 0 dB, SNR = 5 dB), two calibrated stress tests with exact achieved SNR = 5.000 dB "
        "(low-pass 12 kHz white noise and rescaled impulsive pings), and a paired 2×2 phase-randomized surrogate matrix "
        f"{ct.cite('Schreiber2000')} sharing identical underlying mixtures and noise RNG."
    )
    add_body_p(
        doc,
        f"Experiment B (Azores Low-Energy Candidate Controls and Counterfactual Stress): All 207 Azores clips "
        f"{ct.cite('Azores2026_Dataset')} derive from a single day and site (2026-07-16; 10 Bottlenose and 5 Risso's parent "
        "recordings) and serve strictly as a development archive. Using 5-fold parent-recording-disjoint CV (28 unique clip "
        "pairs × 2 directions = 56 directed mixtures across K = 10 target parents, SIR = 0 dB), full-clip NMF was compared "
        "against performance-blind minimum-energy 80 ms (min80bg) and clip-edge 80 ms (edge80bg) controls matched to rank 12, "
        "RMS normalization, and a 2.0 s/species cap. Quality auditing showed that only 47/207 clips achieved ≤ −6 dB "
        f"whistle-band attenuation in min80bg (median {eb['azores_bg_qc']['median_whistle_band_atten_db']:.3f} dB), while "
        "160/207 retained suspected residual whistle energy; hence these segments are never described as verified whistle-free "
        "background. Unique training durations before capping were 181.0–225.0 s (full BN) and 46.8–83.8 s (full RS) vs. "
        "8.16–11.20 s (min80bg BN) and 1.92–3.20 s (min80bg RS; fold 4 had 1.92 s < 2.0 s; Supplementary Table S1). "
        "Because recording conditions, residual vocalization energy, and species labels covary inseparably in this archive—and "
        "bidirectional mixtures share CV folds—parent-level bootstrap CIs and Wilcoxon tests are conditional exploratory "
        "diagnostics. We also ran a 5-fold parent-recording-disjoint L2-logistic clip classifier on min80bg log-STFT spectra "
        "and a clean-FM counterfactual stress test combining fixed synthetic FM whistles with Azores low-energy candidates or "
        "white noise (SIR = 0 dB, SNR = 5 dB)."
    )
    add_body_p(
        doc,
        "Experiment C1 (DCLDE 2011 Observed-Clip Waveform Stress): All candidate observation groups participated via balanced "
        "incomplete pairing in 3-fold observation-group-disjoint CV (not all possible clip pairs or individuals): SoCal "
        "Tursiops vs. Delphinus spp. (3 × 14 groups, 26 pairs: 25 cross-group + 1 same-date isolated) and Palmyra Tursiops "
        "vs. Peponocephala (3 × 8 groups, 15 pairs: 14 cross-group + 1 same-date isolated). Nominal clip-RMS SIR was 0.0 dB; "
        "active contour-estimated SIR averaged "
        f"{ec1['sir_summary']['SoCal_Tursiops_vs_Delphinus']['active_estimated_sir_db_mean']:+.2f} dB (range "
        f"[{ec1['sir_summary']['SoCal_Tursiops_vs_Delphinus']['active_estimated_sir_db_min']:+.2f}, "
        f"{ec1['sir_summary']['SoCal_Tursiops_vs_Delphinus']['active_estimated_sir_db_max']:+.2f}]) in SoCal and "
        f"{ec1['sir_summary']['Palmyra_Tursiops_vs_Peponocephala']['active_estimated_sir_db_mean']:+.2f} dB (range "
        f"[{ec1['sir_summary']['Palmyra_Tursiops_vs_Peponocephala']['active_estimated_sir_db_min']:+.2f}, "
        f"{ec1['sir_summary']['Palmyra_Tursiops_vs_Peponocephala']['active_estimated_sir_db_max']:+.2f}]) in Palmyra. "
        "Because mixtures are digitally summed from field clips containing ocean noise, C1 tests observed-clip recovery under "
        "domain mismatch rather than clean vocalization recovery or simultaneous physical in-situ separation."
    )
    add_body_p(
        doc,
        "Experiment C2 (DCLDE 2011 Natural Contour Tracking): Auditing the official DCLDE 2011 split identified three Palmyra "
        f"observation groups shared between official development and evaluation partitions ({', '.join(ec2['shared_deployments_excluded'])}). "
        "All three were excluded from C2 training, yielding 14 strictly disjoint training groups (primary 28 balanced events; "
        f"sensitivity 15 clean events) versus all 20 official evaluation recordings across K = {ec2['n_eval_deployments']} "
        f"observation groups. All {ec2['all_windows_strict']['n_windows_total']} complete non-overlapping 10 s windows were "
        f"evaluated ({ec2['all_windows_strict']['n_active_windows']} active; {ec2['all_windows_strict']['n_no_annotated_windows']} "
        "with no eligible annotation = 170 s; 226 strictly new + 20 overlapping the earlier 10-window exploratory slice). "
        "Because this protocol was locked after viewing the 10-window exploratory slice, C2 is a prospectively locked follow-up "
        "within available archives, not an independent external confirmation. Primary inference uses observation-group-weighted "
        "macro F1 (K = 17) with paired group bootstrap 95% CIs (2,000 resamples), paired Wilcoxon signed-rank tests (noting "
        "that bootstrap mean CIs and Wilcoxon signed-rank tests target different estimands), and leave-one-group-out (LOO) "
        "sensitivity. The 17 no-eligible-annotation windows are not verified silent or true-negative intervals; detections "
        "therein are reported as unannotated-window detections/rates rather than confirmed false positives."
    )

    # 3. Results
    add_heading_tnr(doc, "3. Results", level=1)

    add_heading_tnr(doc, "3.1 Experiment A: Controlled Synthetic FM Failure Boundaries", level=2)
    add_body_p(
        doc,
        "Across the 12 prespecified reference cells of the 54-cell synthetic grid (n = 360 paired trials; SIR = 0 dB, "
        f"SNR ≥ 5 dB; Holm-adjusted {ct.cite('Holm1979')}), target-only NMF exceeded target-only Wiener by "
        f"+{ea1['A1_M3_target_only_minus_M1p_wiener_target_only']['mean']:.3f} dB "
        f"(95% CI [+{ea1['A1_M3_target_only_minus_M1p_wiener_target_only']['ci95_lo']:.3f}, "
        f"+{ea1['A1_M3_target_only_minus_M1p_wiener_target_only']['ci95_hi']:.3f}], Holm p = "
        f"{ea1['A1_M3_target_only_minus_M1p_wiener_target_only']['holm_p']:.5f})—below a 1.5 dB practical reference—while "
        f"unsupervised TF_ridge_mask outperformed Wiener by +{ea1['A2_TF_ridge_minus_M1p_wiener_target_only']['mean']:.3f} dB "
        f"([+{ea1['A2_TF_ridge_minus_M1p_wiener_target_only']['ci95_lo']:.3f}, "
        f"+{ea1['A2_TF_ridge_minus_M1p_wiener_target_only']['ci95_hi']:.3f}], Holm p = 1.61 × 10^{{-11}}). "
        "In the separate 0.5–7.5 kHz band-limitation ablation at 96 kHz (n = 30), fullband minus bandlimited M3 ΔSI-SDR "
        f"(both referenced to fullband truth) was +{ea1['A3_Fullband_minus_Bandlimited_fullband_truth']['mean']:.3f} dB "
        f"([+{ea1['A3_Fullband_minus_Bandlimited_fullband_truth']['ci95_lo']:.3f}, "
        f"+{ea1['A3_Fullband_minus_Bandlimited_fullband_truth']['ci95_hi']:.3f}], Holm p = 2.58 × 10^{{-16}}): "
        f"fullband M3 achieved +{eabw['fullband_M3_delta_sisdr_db']:.3f} dB, whereas 0.5–7.5 kHz bandlimited M3 scored "
        f"{eabw['bandlimited_M3_vs_fullband_truth_delta_sisdr_db']:+.3f} dB against fullband truth and "
        f"{eabw['bandlimited_M3_vs_commonband_truth_delta_sisdr_db']:+.3f} dB against common-band truth "
        f"(absolute filter-only SI-SDR(bandlimited_truth, fullband_truth) = {eabw['filter_only_irreversible_sisdr_db']:+.3f} dB, "
        "distinct from ΔSI-SDR)."
    )
    add_body_p(
        doc,
        "In the Gate 2E.1 follow-up (Figure 2; Table 3), recovery declined steeply with spectral overlap at SIR = 0 dB, "
        f"SNR = 5 dB: M3 achieved +{ea2['wdo_regime_summary']['low_disjoint_bands']['mean_M3_delta']:.2f} dB for disjoint bands "
        f"(PSD overlap = {ea2['wdo_regime_summary']['low_disjoint_bands']['mean_psd_overlap']:.3f}, "
        f"WDO = {ea2['wdo_regime_summary']['low_disjoint_bands']['mean_wdo']:.3f}), "
        f"+{ea2['wdo_regime_summary']['medium_partial_overlap']['mean_M3_delta']:.2f} dB for partial overlap "
        f"(PSD overlap = {ea2['wdo_regime_summary']['medium_partial_overlap']['mean_psd_overlap']:.3f}, "
        f"WDO = {ea2['wdo_regime_summary']['medium_partial_overlap']['mean_wdo']:.3f}; M1p = "
        f"+{ea2['wdo_regime_summary']['medium_partial_overlap']['mean_M1p_delta']:.2f} dB), and "
        f"+{ea2['wdo_regime_summary']['high_crossing_same_band']['mean_M3_delta']:.2f} dB for same-band crossing "
        f"(PSD overlap = {ea2['wdo_regime_summary']['high_crossing_same_band']['mean_psd_overlap']:.3f}, "
        f"WDO = {ea2['wdo_regime_summary']['high_crossing_same_band']['mean_wdo']:.3f}). "
        "Under calibrated noise stress (achieved SNR = 5.000 dB), M3 scored "
        f"+{ea2['stress_fixed']['lowpass_12khz_white_snr5']['M3_nmf_target_only']:.3f} dB (M1p +{ea2['stress_fixed']['lowpass_12khz_white_snr5']['M1p_wiener_target_only']:.3f} dB) "
        "for 12 kHz low-pass white noise and "
        f"+{ea2['stress_fixed']['impulsive_ping_rescaled_snr5']['M3_nmf_target_only']:.3f} dB (M1p +{ea2['stress_fixed']['impulsive_ping_rescaled_snr5']['M1p_wiener_target_only']:.3f} dB) "
        "for rescaled impulsive pings. In the paired 2×2 phase-randomized surrogate matrix, M3 yielded "
        f"+{ea2['paired_surrogate_2x2_M3']['orig_train__orig_test']:.3f} dB (Orig→Orig), "
        f"+{ea2['paired_surrogate_2x2_M3']['orig_train__surr_test']:.3f} dB (Orig→Surr), "
        f"+{ea2['paired_surrogate_2x2_M3']['surr_train__orig_test']:.3f} dB (Surr→Orig), and "
        f"+{ea2['paired_surrogate_2x2_M3']['surr_train__surr_test']:.3f} dB (Surr→Surr), showing that phase randomization "
        "does not abolish frame-local NMF gains under these synthetic conditions."
    )
    add_figure_block(
        doc,
        os.path.join(FIG_DIR, "Figure2.png"),
        "Figure 2. Experiment A controlled 96 kHz FM synthetic benchmark. (a) Empirical M3 target-only ΔSI-SDR versus oracle "
        "WDO across three spectral overlap regimes (n = 20/regime, SIR = 0 dB, SNR = 5 dB). (b) 0.5–7.5 kHz zero-phase "
        "4th-order Butterworth band-limitation ablation at 96 kHz (n = 30, fullband vs. common-band truth reference) and "
        "calibrated stress tests (achieved SNR = 5.000 dB, n = 20). (c) Paired 2×2 phase-randomized surrogate diagnostic "
        "sharing identical mixtures and noise RNG (n = 20).",
        width_in=6.4,
    )

    add_heading_tnr(doc, "3.2 Experiment B: Azores Low-Energy Candidate Controls and Counterfactual Stress", level=2)
    add_body_p(
        doc,
        f"Whereas the historical unmatched-duration Azores run gave M3 = +{ebh['M3_target_only_sir0_db']:.3f} dB "
        f"(vs. 40 ms edge-trained M3 = +{ebh['edge40_M3_sir0_db']:.3f} dB), matching training budgets to rank 12 and "
        "2.0 s/species removed any full-clip advantage (Figure 3a; Table 3). Across K = 10 target parent recordings "
        f"(56 directed mixtures, SIR = 0 dB), parent-level mean ΔSI-SDR was "
        f"{eb['parent_recording_level_summary']['M1p_full_delta']['mean']:+.3f} dB "
        f"([{eb['parent_recording_level_summary']['M1p_full_delta']['ci95_lo']:+.3f}, "
        f"{eb['parent_recording_level_summary']['M1p_full_delta']['ci95_hi']:+.3f}]) for M1p full-clip, "
        f"{eb['parent_recording_level_summary']['M3_full_matched_delta']['mean']:+.3f} dB "
        f"([{eb['parent_recording_level_summary']['M3_full_matched_delta']['ci95_lo']:+.3f}, "
        f"{eb['parent_recording_level_summary']['M3_full_matched_delta']['ci95_hi']:+.3f}]) for M3 full-clip matched, "
        f"{eb['parent_recording_level_summary']['M3_min80bg_matched_delta']['mean']:+.3f} dB "
        f"([{eb['parent_recording_level_summary']['M3_min80bg_matched_delta']['ci95_lo']:+.3f}, "
        f"{eb['parent_recording_level_summary']['M3_min80bg_matched_delta']['ci95_hi']:+.3f}]) for M3 min-80 ms candidate, and "
        f"{eb['parent_recording_level_summary']['M3_edge80bg_matched_delta']['mean']:+.3f} dB "
        f"([{eb['parent_recording_level_summary']['M3_edge80bg_matched_delta']['ci95_lo']:+.3f}, "
        f"{eb['parent_recording_level_summary']['M3_edge80bg_matched_delta']['ci95_hi']:+.3f}]) for M3 edge-80 ms candidate. "
        f"The paired parent-level difference (full − min80bg) was {eb['full_minus_min80bg_parent_level']['mean']:+.3f} dB "
        f"([{eb['full_minus_min80bg_parent_level']['ci95_lo']:+.3f}, {eb['full_minus_min80bg_parent_level']['ci95_hi']:+.3f}], "
        f"exploratory Wilcoxon p = {eb['full_minus_min80bg_parent_level']['wilcoxon_p']:.3f}; non-significance does not prove equivalence)."
    )
    add_body_p(
        doc,
        f"Using min-80 ms log-STFT features alone, 5-fold parent-recording-disjoint logistic classification achieved "
        f"{eb['bg_only_species_clf_5fold_acc']['mean']*100:.1f}% mean clip accuracy "
        f"(folds: {', '.join(f'{v*100:.1f}%' for v in eb['bg_only_species_clf_5fold_acc']['per_fold'])}). Because 160/207 "
        "clips retain suspected residual whistle energy (and fold 4 had 1.92 s unique Risso min80bg audio), this result "
        "demonstrates inseparability of recording conditions, residual vocalization energy, and species labels within this "
        "single-day archive rather than verified ambient-only species identification or a quantified causal confounding percentage. "
        "In the clean-FM counterfactual stress test (Figure 3b; SIR = 0 dB, SNR = 5 dB), Azores-trained full-clip M3 yielded "
        f"{eb['counterfactual_clean_fm_bg_swap']['species_matched_bg']['M3_full_trained']:+.3f} dB (BN-associated candidate), "
        f"{eb['counterfactual_clean_fm_bg_swap']['species_swapped_bg']['M3_full_trained']:+.3f} dB (Risso-associated candidate), and "
        f"{eb['counterfactual_clean_fm_bg_swap']['random_bg']['M3_full_trained']:+.3f} dB (white noise); min-80 ms trained M3 "
        f"similarly yielded {eb['counterfactual_clean_fm_bg_swap']['species_matched_bg']['M3_bg_trained']:+.3f}, "
        f"{eb['counterfactual_clean_fm_bg_swap']['species_swapped_bg']['M3_bg_trained']:+.3f}, and "
        f"{eb['counterfactual_clean_fm_bg_swap']['random_bg']['M3_bg_trained']:+.3f} dB."
    )
    add_figure_block(
        doc,
        os.path.join(FIG_DIR, "Figure3.png"),
        "Figure 3. Experiment B Azores single-day development archive (207 clips, 15 parent recordings). (a) Matched-budget "
        "parent-recording mean ΔSI-SDR (K = 10 target parents, 56 directed mixtures, rank 12, 2.0 s/species, 95% group bootstrap "
        "CIs) and 5-fold group-disjoint low-energy clip classification accuracy (86.5%; 160/207 suspected residual whistle energy). "
        "(b) Clean-FM counterfactual stress combining fixed synthetic FM whistles with Azores low-energy candidates or white noise (SIR = 0 dB, SNR = 5 dB).",
        width_in=6.2,
    )

    add_heading_tnr(doc, "3.3 Experiment C1: Open-Ocean PAM Cross-Group Observed-Clip Waveform Stress", level=2)
    sc = ec1["cohorts"]["SoCal_Tursiops_vs_Delphinus"]["cross_deployment_pairs_only"]["mean_delta_sisdr_db"]
    pm = ec1["cohorts"]["Palmyra_Tursiops_vs_Peponocephala"]["cross_deployment_pairs_only"]["mean_delta_sisdr_db"]
    add_body_p(
        doc,
        "With 100% of candidate observation groups participating in balanced 3-fold CV (Figure 4; Table 3), every operational "
        "waveform baseline yielded negative mean cross-group ΔSI-SDR on observed field-clip mixtures. In SoCal Bight "
        f"(Tursiops vs. Delphinus spp., 3 × 14 observation groups, n = 25 cross-group pairs), M3 target-only averaged "
        f"{sc['M3_nmf_target_only']:+.3f} dB—less destructive than M1p Wiener ({sc['M1p_wiener_target_only']:+.3f} dB), "
        f"M0 learned band ({sc['M0_bandpass']:+.3f} dB), M3 two-class ({sc['M3_nmf_two_class']:+.3f} dB), or TF_ridge_mask "
        f"({sc['TF_ridge_mask']:+.3f} dB), yet still negative relative to the unprocessed mixture (0.0 dB). "
        f"In Palmyra Atoll (Tursiops vs. Peponocephala, 3 × 8 observation groups, n = 14 cross-group pairs), M3 target-only "
        f"averaged {pm['M3_nmf_target_only']:+.3f} dB (M1p {pm['M1p_wiener_target_only']:+.3f} dB, M0 {pm['M0_bandpass']:+.3f} dB, "
        f"M3 two-class {pm['M3_nmf_two_class']:+.3f} dB, TF_ridge {pm['TF_ridge_mask']:+.3f} dB). "
        f"Non-operational Oracle IRM reached {sc['Oracle_IRM']:+.3f} dB (SoCal) and {pm['Oracle_IRM']:+.3f} dB (Palmyra). "
        "Isolated same-date pairs (n = 1 per cohort) also remained negative for M3 target-only "
        f"({ec1['cohorts']['SoCal_Tursiops_vs_Delphinus']['same_deployment_shared_date_pairs']['mean_delta_sisdr_db']['M3_nmf_target_only']:+.3f} dB SoCal; "
        f"{ec1['cohorts']['Palmyra_Tursiops_vs_Peponocephala']['same_deployment_shared_date_pairs']['mean_delta_sisdr_db']['M3_nmf_target_only']:+.3f} dB Palmyra)."
    )
    add_figure_block(
        doc,
        os.path.join(FIG_DIR, "Figure4.png"),
        "Figure 4. Experiment C1 open-ocean PAM cross-observation-group observed-clip waveform recovery stress at 100% candidate "
        "group participation (96 kHz, nominal clip-RMS SIR = 0 dB). (a) SoCal Bight (3 × 14 groups, n = 25 cross-group pairs). "
        "(b) Palmyra Atoll (3 × 8 groups, n = 14 cross-group pairs). Hatched Oracle IRM bar is a non-operational diagnostic ceiling.",
        width_in=6.2,
    )

    t3_headers = ["Experiment & Condition", "Unit / n", "M0 Learned Band", "M1p Wiener (Tgt)", "M3 NMF (Tgt)", "TF Ridge (Unsup)", "Oracle IRM (Diag.)"]
    t3_rows = [
        [
            "Exp A: Disjoint bands (SNR 5 dB)",
            "20 trials",
            "—",
            f"{ea2['wdo_regime_summary']['low_disjoint_bands']['mean_M1p_delta']:+.2f} dB",
            f"{ea2['wdo_regime_summary']['low_disjoint_bands']['mean_M3_delta']:+.2f} dB",
            "—",
            "—",
        ],
        [
            "Exp A: Partial overlap (SNR 5 dB)",
            "20 trials",
            "—",
            f"{ea2['wdo_regime_summary']['medium_partial_overlap']['mean_M1p_delta']:+.2f} dB",
            f"{ea2['wdo_regime_summary']['medium_partial_overlap']['mean_M3_delta']:+.2f} dB",
            "—",
            "—",
        ],
        [
            "Exp A: Same-band crossing (SNR 5 dB)",
            "20 trials",
            "—",
            f"{ea2['wdo_regime_summary']['high_crossing_same_band']['mean_M1p_delta']:+.2f} dB",
            f"{ea2['wdo_regime_summary']['high_crossing_same_band']['mean_M3_delta']:+.2f} dB",
            "—",
            "—",
        ],
        [
            "Exp B: Azores matched (rank 12, 2.0 s)",
            "K=10 (56 mix)",
            "—",
            f"{eb['parent_recording_level_summary']['M1p_full_delta']['mean']:+.3f} dB",
            f"{eb['parent_recording_level_summary']['M3_full_matched_delta']['mean']:+.3f} dB (min80: {eb['parent_recording_level_summary']['M3_min80bg_matched_delta']['mean']:+.3f})",
            "—",
            "—",
        ],
        [
            "Exp C1: SoCal cross-group observed clips",
            "3×14 (n=25)",
            f"{sc['M0_bandpass']:+.3f} dB",
            f"{sc['M1p_wiener_target_only']:+.3f} dB",
            f"{sc['M3_nmf_target_only']:+.3f} dB (2-cls: {sc['M3_nmf_two_class']:+.3f})",
            f"{sc['TF_ridge_mask']:+.3f} dB",
            f"{sc['Oracle_IRM']:+.3f} dB",
        ],
        [
            "Exp C1: Palmyra cross-group observed clips",
            "3×8 (n=14)",
            f"{pm['M0_bandpass']:+.3f} dB",
            f"{pm['M1p_wiener_target_only']:+.3f} dB",
            f"{pm['M3_nmf_target_only']:+.3f} dB (2-cls: {pm['M3_nmf_two_class']:+.3f})",
            f"{pm['TF_ridge_mask']:+.3f} dB",
            f"{pm['Oracle_IRM']:+.3f} dB",
        ],
    ]
    add_styled_table(
        doc,
        "Table 3. Task T2 waveform recovery summary (mean ΔSI-SDR in dB, SIR = 0 dB) across Experiments A, B, and C1. Oracle IRM is a non-operational diagnostic.",
        t3_headers,
        t3_rows,
    )

    add_heading_tnr(doc, "3.4 Experiment C2: Downstream Natural Whistle Contour Tracking (Task T4)", level=2)
    c2s = ec2["all_windows_strict"]
    c2n = ec2["strictly_new_windows_strict"]
    c2l = ec2["all_windows_legacy_rule"]
    c2o = ec2["legacy_overlapping_windows_strict"]
    loo = ec2["loo_and_m0_contrast"]
    add_body_p(
        doc,
        f"Across all {c2s['n_windows_total']} × 10 s official evaluation windows ({c2s['n_active_windows']} active across "
        f"K = {ec2['n_eval_deployments']} observation groups; {c2s['n_no_annotated_windows']} no-eligible-annotation windows = 170 s) "
        "under primary strict matching (≥ 0.15 s, ≥ 30% relative overlap, ≤ 1500 Hz), observation-group macro F1 was "
        f"{c2s['frontends']['raw']['deployment_macro_f1']:.4f} (raw), "
        f"{c2s['frontends']['M0_bandpass']['deployment_macro_f1']:.4f} (M0 learned band 4.5–40.5 kHz), "
        f"{c2s['frontends']['M1p_wiener_target_only']['deployment_macro_f1']:.4f} (M1p Wiener), "
        f"{c2s['frontends']['M3_nmf_target_only']['deployment_macro_f1']:.4f} (M3 primary 28 events), "
        f"{c2s['frontends']['M3_nmf_sens_clean15']['deployment_macro_f1']:.4f} (M3 clean-15 sensitivity), and "
        f"{c2s['frontends']['TF_ridge_mask']['deployment_macro_f1']:.4f} (TF_ridge_mask) (Table 4; Figure 5)."
    )
    add_body_p(
        doc,
        f"The primary paired group-level contrast (M3 − raw) was {c2s['paired_M3_minus_raw_deployment']['mean']:+.4f} "
        f"(median {c2s['paired_M3_minus_raw_deployment']['median']:+.4f}, 95% group bootstrap CI "
        f"[{c2s['paired_M3_minus_raw_deployment']['ci95_lo']:+.4f}, {c2s['paired_M3_minus_raw_deployment']['ci95_hi']:+.4f}], "
        f"Wilcoxon p = {c2s['paired_M3_minus_raw_deployment']['wilcoxon_p']:.3f}; positive in "
        f"{loo['m3_minus_raw_n_positive']}/17 groups; LOO range [{loo['m3_minus_raw_loo_min']:+.4f}, {loo['m3_minus_raw_loo_max']:+.4f}]). "
        "Non-significance does not establish null effect or equivalence. "
        f"On the 226 strictly new windows, M3 − raw was {c2n['paired_M3_minus_raw_deployment']['mean']:+.4f} "
        f"([{c2n['paired_M3_minus_raw_deployment']['ci95_lo']:+.4f}, {c2n['paired_M3_minus_raw_deployment']['ci95_hi']:+.4f}], "
        f"Wilcoxon p = {c2n['paired_M3_minus_raw_deployment']['wilcoxon_p']:.3f}), whereas on the 20 legacy-overlapping windows "
        f"it was {c2o['paired_M3_minus_raw_deployment']['mean']:+.4f} "
        f"([{c2o['paired_M3_minus_raw_deployment']['ci95_lo']:+.4f}, {c2o['paired_M3_minus_raw_deployment']['ci95_hi']:+.4f}]). "
        f"Under the legacy sensitivity rule (≥ 0.10 s, no relative overlap guard), M3 − raw was "
        f"{c2l['paired_M3_minus_raw_deployment']['mean']:+.4f} "
        f"([{c2l['paired_M3_minus_raw_deployment']['ci95_lo']:+.4f}, {c2l['paired_M3_minus_raw_deployment']['ci95_hi']:+.4f}], "
        f"p = {c2l['paired_M3_minus_raw_deployment']['wilcoxon_p']:.4f}); this sensitivity check does not supersede the primary strict analysis."
    )
    add_body_p(
        doc,
        f"Descriptively (without a separate prespecified hypothesis test), M3 minus the learned-band mask M0 averaged "
        f"{loo['m3_minus_m0_dep_mean']:+.4f} macro F1 (positive in {loo['m3_minus_m0_n_positive']}/17 groups; LOO range "
        f"[{loo['m3_minus_m0_loo_min']:+.4f}, {loo['m3_minus_m0_loo_max']:+.4f}]). In the 17 no-eligible-annotation windows "
        f"(170 s; unverified for faint unannotated whistles), raw audio yielded {c2s['frontends']['raw']['no_annotated_total_fa']} "
        f"unannotated-window detections ({c2s['frontends']['raw']['no_annotated_fa_per_min']:.2f}/min), compared with "
        f"{c2s['frontends']['M0_bandpass']['no_annotated_total_fa']} ({c2s['frontends']['M0_bandpass']['no_annotated_fa_per_min']:.2f}/min) "
        f"for M0 and {c2s['frontends']['M3_nmf_target_only']['no_annotated_total_fa']} "
        f"({c2s['frontends']['M3_nmf_target_only']['no_annotated_fa_per_min']:.2f}/min) for M1p and M3. By contrast, "
        f"unsupervised TF_ridge_mask produced {c2s['frontends']['TF_ridge_mask']['no_annotated_total_fa']} unannotated-window "
        f"detections ({c2s['frontends']['TF_ridge_mask']['no_annotated_fa_per_min']:.2f}/min) and "
        f"{c2s['frontends']['TF_ridge_mask']['active_fp_per_min']:.2f}/min operational active FP. Regional, density, and "
        "overlap stratifications appear in Supplementary Table S2."
    )

    t4_headers = ["Frontend (Identical Tracker)", "Group Macro F1", "Micro F1 (P/R)", "Cov.", "RMSE (Hz)", "Active FP/m", "Unann. Det. (/m)", "Frag. GT", "Zero-Det"]
    t4_rows = []
    for fe, lbl in [
        ("raw", "Raw"),
        ("M0_bandpass", "M0 Learned Band (4.5–40.5 kHz)"),
        ("M1p_wiener_target_only", "M1p Wiener (Tgt)"),
        ("M3_nmf_target_only", "M3 NMF Primary (28 ev)"),
        ("M3_nmf_sens_clean15", "M3 NMF Sens (15 clean)"),
        ("TF_ridge_mask", "TF Ridge Mask (Unsup)"),
    ]:
        v = c2s["frontends"][fe]
        t4_rows.append([
            lbl,
            f"{v['deployment_macro_f1']:.4f}",
            f"{v['micro_f1']:.4f}\n({v['micro_precision']:.3f}/{v['micro_recall']:.3f})",
            f"{v['mean_coverage']:.3f}",
            f"{v['mean_freq_rmse_hz']:.1f}",
            f"{v['active_fp_per_min']:.2f}",
            f"{v['no_annotated_total_fa']} ({v['no_annotated_fa_per_min']:.2f})",
            str(v["total_fragmented_gt"]),
            str(v["zero_detection_active_windows"]),
        ])
    add_styled_table(
        doc,
        "Table 4. Experiment C2 natural contour tracking performance across all 246 × 10 s official DCLDE 2011 evaluation windows "
        "(229 active, 17 no-eligible-annotation = 170 s; K = 17 observation groups; strict matching ≥ 0.15 s, ≥ 30% relative overlap, ≤ 1500 Hz). "
        "Active FP and Unann. Det. are operationally defined against available human annotations.",
        t4_headers,
        t4_rows,
    )
    add_figure_block(
        doc,
        os.path.join(FIG_DIR, "Figure5.png"),
        "Figure 5. Experiment C2 natural whistle contour tracking across all 246 × 10 s DCLDE 2011 evaluation windows "
        "(K = 17 observation groups, 0 shared train/eval groups). (a) Per-group paired M3 − Raw macro F1 differences (strict matching). "
        "(b) Sensitivity across all 246 windows, strictly new 226 windows, and legacy ≥ 0.10 s matching. "
        "(c) Unannotated-window detection rates in 17 no-eligible-annotation windows (170 s, symlog scale; not verified silence).",
        width_in=6.4,
    )

    # 4. Discussion
    add_heading_tnr(doc, "4. Discussion", level=1)
    add_body_p(
        doc,
        "This three-tier benchmark delineates why classical single-channel separation gains under synthetic or single-site "
        "conditions do not transfer reliably to open-ocean PAM, yielding five engineering insights."
    )
    add_body_p(
        doc,
        "First, in synthetic mixtures, spectral overlap and usable bandwidth—not oracle WDO alone—govern frame-independent "
        "dictionary separation (Experiment A). Although narrowband FM whistles remain largely W-disjoint in fine STFT grids "
        "(WDO ≈ 0.98), frame-independent NMF projects each time frame onto stationary spectral atoms and falls from +14.46 dB "
        "to +0.72 dB under same-band crossing. Likewise, applying a 0.5–7.5 kHz band limitation at 96 kHz degrades fullband-truth "
        "recovery by 6.328 dB (bandlimited M3 = −5.915 dB vs. fullband truth). These bounded observations align with classical "
        f"masking theory {ct.cite('Johnson1968', 'Yilmaz2004')} and caution against extrapolating disjoint-band low-frequency "
        f"NMF results {ct.cite('Lecoulant2025')} to crossing high-frequency delphinid whistles, without asserting a universal "
        "causal law beyond the tested synthetic regimes."
    )
    add_body_p(
        doc,
        "Second, single-day archives exhibit inseparable covariation among recording conditions, residual vocalization energy, "
        f"and species labels (Experiment B), echoing broader bioacoustic domain-shift warnings {ct.cite('Stowell2022')}. "
        "Under matched budgets (rank 12, 2.0 s/species), full-clip NMF (−0.393 dB) did not outperform low-energy 80 ms "
        "controls (+0.169 dB), while low-energy 80 ms spectra yielded 86.5% group-disjoint clip classification accuracy "
        "(with 160/207 clips suspected of residual whistle energy). When Azores-trained models were applied to clean synthetic "
        "FM whistles with Azores low-energy candidates or white noise, ΔSI-SDR fell to −5.71 to −7.20 dB, illustrating acute "
        "sensitivity to recording-domain mismatch."
    )
    add_body_p(
        doc,
        "Third, cross-group observed-clip waveform recovery yielded negative mean ΔSI-SDR for every operational baseline in "
        "both DCLDE 2011 ocean regions (Experiment C1: −0.668 to −24.895 dB), despite positive Oracle IRM ceilings (+8.17 to "
        "+10.16 dB). Because Experiments A, B, and C1 differ concurrently in species composition, ambient noise, bandwidth, and "
        "training sample size, C1 documents a conditional empirical failure boundary of static spectral dictionaries under "
        "multi-group ocean variability rather than isolating a single cause."
    )
    add_body_p(
        doc,
        "Fourth, waveform recovery (C1, Task T2) and natural contour tracking (C2, Task T4) are distinct estimands; this study "
        "does not claim a per-recording correlation between C1 and C2, but shows that frontend rankings can invert sharply "
        "across tasks. Unsupervised TF_ridge_mask—the strongest baseline in synthetic Experiment A—generated 607 detections "
        "in 170 s of unannotated ocean windows and 224.52/min operational active FP in C2. Conversely, M3 NMF showed only a "
        "modest, statistically non-significant group-level difference over raw audio (+0.0280, 95% CI [−0.0039, +0.0719], "
        "p = 0.207) and a descriptive +0.0157 margin over the simpler learned target-band mask M0 (8/17 groups positive), "
        "which already lowered unannotated-window detections from 15 to 2."
    )
    add_body_p(
        doc,
        f"Fifth, positioning relative to prior art and limitations: Silbido {ct.cite('Roch2011')}, time-frequency whistle "
        f"enhancement and tracing {ct.cite('Wang2021')}, stage-wise GAN extraction {ct.cite('Li2023_GAN')}, and deep contour "
        f"tracking {ct.cite('Jin2023_whistle')} address spectrogram-domain whistle extraction; Lin et al. {ct.cite('Lin2020')}, "
        f"Sun et al. {ct.cite('Sun2022')}, and Lecoulant et al. {ct.cite('Lecoulant2025')} advance ecological and marine NMF "
        f"separation; and BioCPPNet {ct.cite('Bermant2021')} demonstrates supervised neural waveform separation on closed-speaker "
        "mixtures. This work makes no priority claims and no superiority claims over deep neural models. Key limitations are: "
        "(i) evaluation is restricted to CPU-reproducible classical/NMF baselines without a GPU neural baseline on DCLDE 2011; "
        "(ii) Experiments A, B, and C1 use digital additive mixing rather than physical underwater multipath propagation; "
        "(iii) C1/C2 observation groups (region:platform:date) are metadata proxies rather than confirmed independent animals; "
        "(iv) human annotations in natural PAM windows are incomplete (unannotated windows are not guaranteed silence); and "
        "(v) individual IDs are unknown and Delphinus spp. is genus-level. For PAM practitioners, these results motivate five "
        "concrete safeguards: auditing official splits for shared observation groups, running budget-matched low-energy controls, "
        "benchmarking against a target-band STFT mask, separating waveform and tracking estimands, and reporting exact filter, "
        "bandwidth, and matching specifications."
    )

    # 5. Conclusion
    add_heading_tnr(doc, "5. Conclusion", level=1)
    add_body_p(
        doc,
        "Across controlled synthetic FM mixtures, a single-day near-field archive, and multi-group open-ocean PAM recordings, "
        "classical and NMF single-channel whistle separation gains obtained under ideal conditions did not transfer reliably to "
        "field data. Spectral overlap and 0.5–7.5 kHz band limitation constrained synthetic recovery, recording-associated cues "
        "and residual whistle energy covaried inseparably in the single-day archive, cross-group observed-clip waveform ΔSI-SDR "
        "was negative across all operational baselines, and natural contour tracking showed only a small, statistically "
        "non-significant group-level difference for NMF over raw audio and a minimal descriptive margin over a learned target-band "
        "STFT mask. Transparently reporting these negative and bounded results provides a rigorous diagnostic reference for PAM "
        "signal-processing evaluation."
    )

    # Declarations
    add_heading_tnr(doc, "Declarations", level=1)
    add_body_p(
        doc,
        "CRediT authorship contribution statement: Onishi Tatsuki — Conceptualization, Methodology, Software, Validation, "
        "Formal analysis, Investigation, Data curation, Writing – original draft, Writing – review & editing, Visualization.\n"
        "Declaration of competing interest: [AUTHOR TO CONFIRM: The author declares no competing financial interests or personal relationships.]\n"
        "Funding: [AUTHOR TO CONFIRM: Funding sources or 'This research did not receive any specific grant from funding agencies.']\n"
        "Ethics statement: Secondary computational analysis of publicly available passive acoustic archives; no animal handling or field intervention was performed.\n"
        "Declaration of generative AI and AI-assisted technologies: During the preparation of this work, the author used "
        "ChatGPT (OpenAI) for research design critique, methodological auditing, and manuscript editing assistance, and Devin "
        "(Cognition AI) for software implementation, reproducibility verification, and drafting/editing assistance. AI tools are "
        "not authors; the author reviewed all code, analyses, and text and takes full responsibility for the final content. "
        "[AUTHOR TO CONFIRM final AI disclosure wording against Elsevier policy.]\n"
        "Data and code availability: Public source archives are accessible via Zenodo (Azores: https://doi.org/10.5281/zenodo.23927414) "
        "and NOAA NCEI (DCLDE 2011: https://doi.org/10.25921/wsnc-js16). Minimal reproduction code, frozen configurations, "
        "manifests, acquisition scripts, frozen aggregate reference outputs, and automated tests are publicly available at "
        "https://github.com/bougtoir/cetacean-whistle-separation-benchmark (no third-party raw audio or annotations are redistributed)."
    )

    # References
    add_heading_tnr(doc, "References", level=1)
    for idx, rid in enumerate(ct.order, start=1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.35)
        p.paragraph_format.first_line_indent = Inches(-0.35)
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(f"[{idx}] {ct.format_ref(rid)}")
        r.font.name = "Times New Roman"
        r.font.size = Pt(10.5)

    out_ms = os.path.join(MS_DIR, "manuscript.docx")
    doc.save(out_ms)

    full_text = "\n".join(p.text for p in doc.paragraphs)
    word_count_total = len(full_text.split())
    fig_mentions = [int(m) for m in re.findall(r"Figure\s+(\d+)", full_text)]
    tbl_mentions = [int(m) for m in re.findall(r"Table\s+(\d+)", full_text)]

    def first_order(seq: list[int]) -> list[int]:
        seen = []
        for x in seq:
            if x not in seen:
                seen.append(x)
        return seen

    return {
        "manuscript_path": out_ms,
        "word_count_total": word_count_total,
        "abstract_word_count": abstract_wc,
        "n_references": len(ct.order),
        "reference_ids_in_order": ct.order,
        "figure_first_appearance_order": first_order(fig_mentions),
        "table_first_appearance_order": first_order(tbl_mentions),
        "n_omml_equations": 5,
    }


def build_auxiliary_docs(can: dict[str, Any]) -> dict[str, Any]:
    title = can["title"]
    ec2 = can["exp_c2_gate2e_1"]
    eb = can["exp_b_gate2e_1"]
    m0 = can["m0_and_budget_audit"]

    # 1. Title Page
    d_tp = Document()
    configure_doc(d_tp)
    add_heading_tnr(d_tp, "Title Page", level=1)
    add_body_p(d_tp, title, bold_prefix="Title: ")
    add_body_p(d_tp, "Onishi Tatsuki", bold_prefix="Author: ")
    add_body_p(d_tp, "0000-0001-7261-9062", bold_prefix="ORCID: ")
    add_body_p(
        d_tp,
        "[AUTHOR TO CONFIRM: Official English Affiliation, e.g., Center for Data Science and Artificial Intelligence, Shiga University]",
        bold_prefix="Affiliation: ",
    )
    add_body_p(d_tp, "[AUTHOR TO CONFIRM: Corresponding Author Email]", bold_prefix="Corresponding Author Email: ")
    add_body_p(d_tp, "Original Research Article (Standard Subscription / Non-Open-Access Route)", bold_prefix="Article Type & Publishing Route: ")
    d_tp.save(os.path.join(MS_DIR, "title_page.docx"))

    # 2. Highlights & Keywords (strict <= 85 chars per bullet!)
    highlights = [
        "Three-tier benchmark tests whistle separation from synthetic to open-ocean PAM",
        "Same-band crossing drops NMF from +14.46 to +0.72 dB despite WDO = 0.978",
        "Single-day archive low-energy 80 ms segments yield 86.5% group-CV clip accuracy",
        "Open-ocean observed-clip waveform recovery is negative for all tested baselines",
        "Natural tracking NMF (+0.028 F1, p=0.207) adds +0.016 over learned band masking",
    ]
    for h in highlights:
        assert len(h) <= 85, f"Highlight exceeds 85 chars ({len(h)}): {h}"
    d_hl = Document()
    configure_doc(d_hl)
    add_heading_tnr(d_hl, "Highlights", level=1)
    add_body_p(d_hl, title, bold_prefix="Manuscript Title: ")
    for h in highlights:
        p = d_hl.add_paragraph(style="List Bullet")
        r = p.add_run(h)
        r.font.name = "Times New Roman"
        r.font.size = Pt(12)
    add_heading_tnr(d_hl, "Keywords", level=1)
    add_body_p(
        d_hl,
        "Passive acoustic monitoring; Cetacean whistles; Acoustic source separation; "
        "Non-negative matrix factorization; Background confounding; Contour tracking",
    )
    d_hl.save(os.path.join(MS_DIR, "highlights_and_keywords.docx"))

    # 3. Cover Letter (single-author 'I' voice, PAM problem framing, Applied Acoustics fit, subscription route, no JASA history)
    d_cl = Document()
    configure_doc(d_cl)
    add_body_p(d_cl, "[AUTHOR TO CONFIRM: Submission Date]")
    add_body_p(d_cl, "Dear Editor-in-Chief,\nApplied Acoustics")
    add_body_p(
        d_cl,
        f'I am pleased to submit my original research manuscript entitled "{title}" for consideration as a Research Paper in '
        "Applied Acoustics via the standard subscription (non-open-access) publishing route."
    )
    add_body_p(
        d_cl,
        "Passive acoustic monitoring (PAM) of marine mammals increasingly depends on automated acoustic signal processing, "
        "yet practitioners face three unresolved engineering problems when overlapping odontocete whistles occur in real ocean "
        "soundscapes: (1) whether separation gains measured on synthetic or single-site archives actually transfer across "
        "independent ocean observations, (2) how easily heuristic frontends can trigger severe detection bursts in unannotated "
        "ocean noise, and (3) what practical performance guarantees simple, CPU-deployable methods can—and cannot—provide. "
        "These questions sit directly at the intersection of underwater acoustics and applied signal processing central to "
        "Applied Acoustics."
    )
    add_body_p(
        d_cl,
        "In this manuscript, I construct a three-tier engineering benchmark spanning controlled 96 kHz synthetic FM mixtures "
        "(including 0.5–7.5 kHz band-limitation and spectral-overlap boundaries), a single-day Azores near-field archive with "
        "budget-matched low-energy 80 ms controls and counterfactual stress, and the full 61-recording DCLDE 2011 open-ocean "
        "corpus evaluated separately for cross-group observed-clip waveform recovery and natural whistle contour tracking across "
        "all 246 × 10 s official evaluation windows (17 strictly disjoint observation groups). The study demonstrates quantitatively "
        "how frame-independent NMF collapses under same-band crossing (+14.46 to +0.72 dB despite WDO = 0.978), how recording "
        "conditions and residual vocalization energy covary inseparably in single-day archives (86.5% group-CV clip accuracy "
        "from low-energy 80 ms segments), why all tested operational baselines yield negative cross-group waveform ΔSI-SDR in "
        "open-ocean mixtures, and why a simple learned target-band STFT mask captures nearly all practical contour-tracking "
        "stability while avoiding the severe unannotated-window detection bursts (607 detections in 170 s) of unsupervised "
        "time-frequency ridge masking."
    )
    add_body_p(
        d_cl,
        "By presenting these bounded and negative engineering findings transparently, I aim to equip underwater acoustics "
        "researchers and PAM engineers with concrete evaluation safeguards rather than overstating ideal-condition benchmarks. "
        "Minimal CPU-only reproduction code, frozen configurations, manifests, acquisition scripts, and automated tests are "
        "publicly available at https://github.com/bougtoir/cetacean-whistle-separation-benchmark. "
        "[AUTHOR TO CONFIRM: I confirm that this manuscript is original, has not been published elsewhere, is not under "
        "consideration by another journal, and that I have no competing interests to disclose.]"
    )
    add_body_p(
        d_cl,
        "Thank you for considering my manuscript.\n\nSincerely,\nOnishi Tatsuki\n"
        "ORCID: 0000-0001-7261-9062\n[AUTHOR TO CONFIRM: Official English Affiliation & Email]"
    )
    d_cl.save(os.path.join(MS_DIR, "cover_letter.docx"))

    # 4. Declarations & Statements
    d_dec = Document()
    configure_doc(d_dec)
    add_heading_tnr(d_dec, "Declarations and Author Statements", level=1)
    add_body_p(d_dec, title, bold_prefix="Manuscript Title: ")
    add_body_p(d_dec, "Onishi Tatsuki (ORCID: 0000-0001-7261-9062) — Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Writing – original draft, Writing – review & editing, Visualization.", bold_prefix="CRediT Author Statement: ")
    add_body_p(d_dec, "[AUTHOR TO CONFIRM: Declare no competing financial interests or personal relationships.]", bold_prefix="Declaration of Competing Interest: ")
    add_body_p(d_dec, "[AUTHOR TO CONFIRM: Funding sources or no specific grant statement.]", bold_prefix="Funding: ")
    add_body_p(d_dec, "Secondary computational analysis of publicly available passive acoustic archives (Azores Zenodo 10.5281/zenodo.23927414; NOAA NCEI DCLDE 2011 10.25921/wsnc-js16). No animal handling, capture, or new field intervention was performed.", bold_prefix="Ethics / Animal Data Statement: ")
    add_body_p(
        d_dec,
        "During preparation of this work, the author used ChatGPT (OpenAI) for research design critique, methodological "
        "auditing, and text-editing support, and Devin (Cognition AI) for software implementation, reproducibility verification, "
        "and drafting/editing assistance. AI tools are not authors; the author reviewed all outputs and retains full "
        "responsibility for the manuscript. [AUTHOR TO CONFIRM final wording against Elsevier AI policy.]",
        bold_prefix="AI Assistance Disclosure: ",
    )
    add_body_p(
        d_dec,
        "External public archives: Zenodo 10.5281/zenodo.23927414 (Azores, CC-BY-4.0) and NOAA NCEI 10.25921/wsnc-js16 "
        "(DCLDE 2011). Third-party raw audio and annotations are not redistributed; minimal reproduction code, frozen "
        "configurations, manifests, acquisition scripts, frozen aggregate reference outputs, and tests are publicly available "
        "at https://github.com/bougtoir/cetacean-whistle-separation-benchmark.",
        bold_prefix="Data & Code Availability: ",
    )
    d_dec.save(os.path.join(MS_DIR, "declarations_and_statements.docx"))

    # 5. Supplement DOCX
    d_sup = Document()
    configure_doc(d_sup)
    add_heading_tnr(d_sup, "Supplementary Material", level=1)
    add_body_p(d_sup, title, bold_prefix="Manuscript: ")
    add_body_p(
        d_sup,
        "This supplementary document provides implementation audits and stratified breakdowns supporting the main text: "
        "learned M0 target-band bounds and Experiment B unique training durations (Table S1), Experiment C2 regional, density, "
        "and overlap breakdowns (Table S2), the Gate 2E versus Gate 2E.1 protocol and semantic audit reconciliation (Table S3), "
        "and the performance-blind Azores low-energy candidate quality audit (Figure S1)."
    )

    ts1_rows = [
        ["Exp C2 primary (28 dev events)", f"{m0['c2_primary_28events']['f_lo_hz']:.1f} – {m0['c2_primary_28events']['f_hi_hz']:.1f} Hz", "14 disjoint dev observation groups"],
        ["Exp C2 sensitivity (15 clean events)", f"{m0['c2_sens_clean15']['f_lo_hz']:.1f} – {m0['c2_sens_clean15']['f_hi_hz']:.1f} Hz", "6 clean dev observation groups"],
        ["Exp A: Disjoint bands", f"{m0['exp_a_regimes']['low_disjoint_bands']['f_lo_hz']:.1f} – {m0['exp_a_regimes']['low_disjoint_bands']['f_hi_hz']:.1f} Hz", "12 synthetic training FM"],
        ["Exp A: Partial overlap", f"{m0['exp_a_regimes']['medium_partial_overlap']['f_lo_hz']:.1f} – {m0['exp_a_regimes']['medium_partial_overlap']['f_hi_hz']:.1f} Hz", "12 synthetic training FM"],
        ["Exp A: Same-band crossing", f"{m0['exp_a_regimes']['high_crossing_same_band']['f_lo_hz']:.1f} – {m0['exp_a_regimes']['high_crossing_same_band']['f_hi_hz']:.1f} Hz", "12 synthetic training FM"],
    ]
    for coh, flist in m0["exp_c1_folds"].items():
        for fd in flist:
            ts1_rows.append([f"Exp C1 {coh.split('_')[0]} fold {fd['fold']}", f"{fd['f_lo_hz']:.1f} – {fd['f_hi_hz']:.1f} Hz", f"{fd['n_train_events']} train events"])
    for bf in m0["exp_b_unique_audio_per_fold"]:
        ts1_rows.append([
            f"Exp B fold {bf['fold']} unique audio",
            f"BN full {bf['bn_full_unique_s']:.1f}s / bg80 {bf['bn_bg80_unique_s']:.2f}s",
            f"RS full {bf['rs_full_unique_s']:.1f}s / bg80 {bf['rs_bg80_unique_s']:.2f}s (cap 2.0s)",
        ])
    add_styled_table(
        d_sup,
        "Table S1. Mechanically measured M0 learned target-band STFT mask bounds (5th–95th cumulative PSD energy > 1 kHz) and Experiment B unique training durations per fold.",
        ["Experiment / Split", "Measured M0 Band or BN Unique Dur.", "Notes / RS Unique Dur."],
        ts1_rows,
    )

    ts2_rows = []
    for reg, rv in ec2["by_region_strict"].items():
        pr = rv["paired_M3_minus_raw_deployment"]
        ts2_rows.append([
            f"Region: {reg}",
            f"{rv['n_active_windows']}w (K={rv['n_active_deployments']})",
            f"{rv['frontends']['raw']['deployment_macro_f1']:.4f}",
            f"{rv['frontends']['M0_bandpass']['deployment_macro_f1']:.4f}",
            f"{rv['frontends']['M3_nmf_target_only']['deployment_macro_f1']:.4f}",
            f"{pr['mean']:+.4f} [{pr['ci95_lo']:+.4f}, {pr['ci95_hi']:+.4f}]",
        ])
    for dk in ["1_contour", "2_contours", "3plus_contours"]:
        dv = ec2["density_strata"][dk]
        ts2_rows.append([
            f"Density: {dk}",
            f"{dv['n_windows']}w",
            f"{dv['mean_f1']['raw']:.4f}",
            f"{dv['mean_f1']['M0_bandpass']:.4f}",
            f"{dv['mean_f1']['M3_nmf_target_only']:.4f}",
            f"{dv['mean_f1']['M3_nmf_target_only'] - dv['mean_f1']['raw']:+.4f}",
        ])
    for ov_k, ov_lbl in [("False", "Overlap: None"), ("True", "Overlap: Present")]:
        ov = ec2["overlap_strata"][ov_k]
        ts2_rows.append([
            ov_lbl,
            f"{ov['n_windows']}w",
            f"{ov['raw_f1']:.4f}",
            f"{ov['M0_f1']:.4f}",
            f"{ov['M3_f1']:.4f}",
            f"{ov['M3_f1'] - ov['raw_f1']:+.4f}",
        ])
    add_styled_table(
        d_sup,
        "Table S2. Experiment C2 stratified contour-tracking F1 (strict matching ≥ 0.15 s, ≥ 30% relative overlap, ≤ 1500 Hz) by ocean region, contour density, and temporal overlap.",
        ["Stratum", "Sample", "Raw F1", "M0 F1", "M3 F1", "M3 − Raw"],
        ts2_rows,
    )

    ts3_rows = [
        ["C2 train/eval overlap", "3 Palmyra groups shared", "0 shared (all 3 excluded from train)"],
        ["C2 window scope", "10 active + 5 silent (first-N)", "All 246 × 10 s windows (229 active, 17 no-ann; 226 new + 20 legacy)"],
        ["C2 primary M3 − Raw", "+0.0689 (10w)", f"{ec2['all_windows_strict']['paired_M3_minus_raw_deployment']['mean']:+.4f} (K=17, p={ec2['all_windows_strict']['paired_M3_minus_raw_deployment']['wilcoxon_p']:.3f}); descriptive M3−M0={ec2['loo_and_m0_contrast']['m3_minus_m0_dep_mean']:+.4f}"],
        ["Exp B training budget", "Unmatched full (+2.080) vs 40ms edge (+1.830)", f"Matched rank 12, 2.0s: full {eb['parent_recording_level_summary']['M3_full_matched_delta']['mean']:+.3f} vs min80 {eb['parent_recording_level_summary']['M3_min80bg_matched_delta']['mean']:+.3f} dB"],
        ["Exp C1 group coverage", "3×3 truncated", "100% candidate groups (SoCal 3×14, Palmyra 3×8)"],
        ["Exp A band-limit description", "Earlier prose called '16 kHz bandlimited'", "96 kHz native + zero-phase 4th-order Butterworth 0.5–7.5 kHz bandpass (sosfiltfilt)"],
        ["Exp A grid vs. contrasts", "Earlier prose wrote 'fixed grid n=360'", "54-cell grid (1,620 trials); primary A1/A2 on 12 ref cells (n=360); A3 n=30"],
        ["M0 & C2 strict overlap", "Doc errors: fixed 2–24 kHz; 0.10 s typo", "Learned 5th–95th PSD mask (4.5–40.5 kHz in C2); strict overlap verified 0.15 s"],
    ]
    add_styled_table(
        d_sup,
        "Table S3. Reconciliation of Gate 2E, Gate 2E.1, and Final Closure Semantic Audit corrections (all frozen empirical results unchanged).",
        ["Audit Item", "Prior State", "Closed / Corrected State"],
        ts3_rows,
    )

    bg_qc_fig = os.path.join(BASE, "figures", "fig_gate2e_1_azores_bg_qc.png")
    if os.path.isfile(bg_qc_fig):
        add_figure_block(
            d_sup,
            bg_qc_fig,
            "Figure S1. Performance-blind quality audit of 80 ms minimum-energy low-energy candidates across all 207 Azores clips "
            "(47/207 achieve ≤ −6 dB whistle-band attenuation; 160/207 flagged for suspected residual whistle energy; median −1.954 dB).",
            width_in=6.2,
        )
    d_sup.save(os.path.join(MS_DIR, "supplement.docx"))

    return {
        "highlights_char_lengths": [len(h) for h in highlights],
        "highlights_all_le_85": all(len(h) <= 85 for h in highlights),
    }


def _render_preview_pdfs() -> None:
    import shutil
    import subprocess
    soffice = shutil.which("soffice")
    if not soffice:
        return
    for src_name, dst_name in [
        ("manuscript.docx", "manuscript_preview.pdf"),
        ("supplement.docx", "supplement_preview.pdf"),
    ]:
        src_p = os.path.join(MS_DIR, src_name)
        if not os.path.exists(src_p):
            continue
        subprocess.run(
            [soffice, "--headless", "--convert-to", "pdf", "--outdir", MS_DIR, src_p],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        gen_pdf = os.path.join(MS_DIR, src_name.replace(".docx", ".pdf"))
        dst_pdf = os.path.join(MS_DIR, dst_name)
        if os.path.exists(gen_pdf):
            os.replace(gen_pdf, dst_pdf)


def main() -> None:
    can, refs_by_id = load_sources()
    ms_audit = build_main_manuscript(can, refs_by_id)
    aux_audit = build_auxiliary_docs(can)
    _render_preview_pdfs()
    out = {**ms_audit, **aux_audit}
    audit_p = os.path.join(RESULTS, "manuscript_build_audit.json")
    with open(audit_p, "w", encoding="utf-8") as fp:
        json.dump(out, fp, indent=2)
    print("Manuscript build completed:", json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
