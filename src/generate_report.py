from pathlib import Path
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

BLK = RGBColor(0x00, 0x00, 0x00)


def arial(run, sz=9.5, b=False, i=False):
    run.font.name = "Arial"
    run.font.size = Pt(sz)
    run.bold = b
    run.italic = i
    run.font.color.rgb = BLK
    rPr = run._r.get_or_add_rPr()
    rf = rPr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rPr.insert(0, rf)
    for k in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rf.set(qn(k), "Arial")


def bdr(p, sz="6"):
    xml = (
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:bottom w:val="single" w:sz="{sz}"'
        f' w:space="3" w:color="000000"/></w:pBdr>'
    )
    p._p.get_or_add_pPr().append(parse_xml(xml))


def hdr(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.keep_with_next = True
    bdr(p, "4")
    arial(p.add_run(text), sz=11.5, b=True)


def txt(doc, s, after=5.5):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.15
    arial(p.add_run(s), sz=9.5)


def blt(doc, lead, s):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.22)
    p.paragraph_format.first_line_indent = Inches(-0.12)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.12
    arial(p.add_run("-  "), sz=9.5)
    arial(p.add_run(lead), sz=9.5, b=True)
    arial(p.add_run(s), sz=9.5)


def pad(cell, tb=50, lr=70):
    xml = (
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{tb}" w:type="dxa"/>'
        f'<w:left w:w="{lr}" w:type="dxa"/>'
        f'<w:bottom w:w="{tb}" w:type="dxa"/>'
        f'<w:right w:w="{lr}" w:type="dxa"/></w:tcMar>'
    )
    cell._tc.get_or_add_tcPr().append(parse_xml(xml))


def tbl(doc, heads, rows, widths):
    t = doc.add_table(rows=1, cols=len(heads))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    tpr = t._tbl.tblPr
    old = tpr.find(qn("w:tblBorders"))
    if old is not None:
        tpr.remove(old)
    bxml = (
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        '<w:left w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
        '<w:right w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '</w:tblBorders>'
    )
    tpr.append(parse_xml(bxml))
    hr = t.rows[0]
    hr._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    for i, h in enumerate(heads):
        c = hr.cells[i]
        c.width = Inches(widths[i])
        pad(c, tb=60, lr=65)
        p = c.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        arial(p.add_run(h), sz=8.5, b=True)
    for rdata in rows:
        r = t.add_row()
        r._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for i, v in enumerate(rdata):
            c = r.cells[i]
            c.width = Inches(widths[i])
            pad(c, tb=48, lr=65)
            p = c.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.08
            arial(p.add_run(str(v)), sz=8.2)
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def main():
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.65)
        sec.bottom_margin = Inches(0.65)
        sec.left_margin = Inches(0.65)
        sec.right_margin = Inches(0.65)
    doc.styles["Normal"].font.name = "Arial"
    doc.styles["Normal"].font.size = Pt(9.5)
    doc.styles["Normal"].font.color.rgb = BLK

    pt = doc.add_paragraph()
    pt.paragraph_format.space_after = Pt(4)
    arial(pt.add_run("Freight Rate ML Assessment - Technical Report"), 16, True)
    ps = doc.add_paragraph()
    ps.paragraph_format.space_after = Pt(10)
    bdr(ps, "12")
    sub = (
        "Chronological Validation, Data Remediation, Model Architecture, "
        "and December 2025 Forecast"
    )
    arial(ps.add_run(sub), 9.5, False, True)

    hdr(doc, "1. Executive Summary")
    txt(doc, (
        "This report documents the end-to-end machine learning pipeline built "
        "to predict truckload freight rates (posted_rate) across 12,000 "
        "loads in November-December 2025 (validation.csv) and a fixed 31-day "
        "December 2025 schedule (Lexington to Fort Wayne, 360 mi, Dry Van, "
        "32,000 lb). Training data (train_test.csv) spans 48,000 labeled "
        "loads from January 1 to October 31, 2025."
    ))
    txt(doc, (
        "EDA identified a strict forward-in-time horizon, 8 unseen cities in "
        "validation, sign-flipped negative weights, missing market_index and "
        "weight values, short-haul minimum distance floors, and 530 extreme "
        "rate-per-mile outliers (1.10%). We engineered 42 coordinate-based "
        "geospatial, periodic harmonic, equipment, and market-interaction "
        "features, modeled normalized rpm = posted_rate / distance, and "
        "trained a 3-seed ensemble of LightGBM (Huber, 45%), XGBoost "
        "(L1, 35%), and HistGradientBoosting (L1, 20%). Mean out-of-time "
        "MAPE across two 2-month holdouts was 5.62% overall (3.72% MAPE, "
        "$80.72 MAE, R2 = 0.82 on clean loads) vs. 11.17% for Ridge."
    ))

    hdr(doc, "2. Dataset Overview & Exploratory Findings")
    tbl(doc,
        ["File", "Rows", "Cols", "Date Span", "Notes"],
        [
            ["data/train_test.csv", "48,000", "14",
             "2025-01-01 to 2025-10-31", "Labeled historical loads"],
            ["data/validation.csv", "12,000", "13",
             "2025-11-01 to 2025-12-31", "Unlabeled future loads; 8 new cities"],
            ["data/december_chart_inputs.csv", "31", "7",
             "2025-12-01 to 2025-12-31", "Fixed lane, Dry Van, 360 mi, 32k lb"],
            ["data/validation_predictions_template.csv", "12,000", "2",
             "N/A", "load_id,predicted_rate template"],
        ],
        [2.25, 0.65, 0.45, 1.75, 2.10],
    )
    blt(doc, "Market signal: ", (
        "market_index tracks a tight daily market-wide level (std 0.02599 on "
        "2025-12-15), moving up mid-week and dipping on weekends."
    ))
    blt(doc, "Outliers: ", (
        "47,470 train rows are normal (mean posted_rate $2,345.85, rpm "
        "$2.184/mi), while 530 rows are extreme (mean $4,893.83, rpm "
        "$4.993/mi) with similar distance, weight, and market_index."
    ))

    hdr(doc, "3. Data-Quality Issues & Remediation")
    tbl(doc,
        ["Issue", "Scope", "Impact", "Fix in src/features.py"],
        [
            ["Sign-flipped weights",
             "292 train, 145 val rows (min -47,500 lb)",
             "Inverts payload effect in raw data",
             "Applied abs(weight); kept weight_was_neg flag"],
            ["Missing values",
             "weight: 300 train, 165 val; market_index: 374 train, 249 val",
             "Breaks interactions & December inputs",
             "Same-day median market_index; missing flags"],
            ["Short-haul floors",
             "111 train, 34 val rows (dist/hav ratio > 1.6)",
             "Distorts naive road-vs-air checks",
             "Kept distance; added hav_mi & dist_ratio"],
            ["Unseen cities",
             "8 new cities in validation.csv",
             "City IDs fail to generalize",
             "Used lat/lon, midpoint, deltas, and bearing"],
            ["Target outliers",
             "530 train rows (1.10%) outside rpm 0.7-5.0",
             "MSE loss skews predictions upward",
             "Modeled rpm with Huber & L1 robust losses"],
            ["Missing Dec cols",
             "No lat/lon, market_index, quote_signal",
             "Prevents direct inference",
             "Mapped city coords, daily mkt, median quote"],
        ],
        [1.25, 1.95, 1.80, 2.20],
    )

    hdr(doc, "4. Chronological Validation Split & Results")
    txt(doc, (
        "To mirror the 2-month future horizon (Nov-Dec 2025) and avoid "
        "temporal leakage from random K-fold splits, src/validate.py uses "
        "expanding-window chronological holdouts:"
    ))
    blt(doc, "Fold 1: ", (
        "Train Jan-Jun (28,806 loads) -> Val Jul-Aug (9,671 loads)."
    ))
    blt(doc, "Fold 2: ", (
        "Train Jan-Aug (38,477 loads) -> Val Sep-Oct (9,523 loads)."
    ))
    txt(doc, (
        "Models predict normalized rpm and multiply back by billed distance. "
        "Clean subset tracks rows with rpm in [0.7, 5.0]:"
    ), after=4.0)
    tbl(doc,
        ["Split / Model", "RMSE", "MAE", "MAPE", "R2",
         "RMSE(C)", "MAE(C)", "MAPE(C)"],
        [
            ["F1 Ridge (RPM)", "710.64", "354.51", "15.04%", "0.7727",
             "401.07", "309.79", "13.09%"],
            ["F1 LightGBM (Huber)", "629.09", "140.02", "6.10%", "0.8219",
             "164.24", "92.13", "4.27%"],
            ["F1 XGBoost (L1)", "632.43", "151.21", "6.47%", "0.8200",
             "176.79", "103.46", "4.65%"],
            ["F1 HistGradBoost (L1)", "630.44", "140.64", "6.17%", "0.8211",
             "166.46", "92.67", "4.34%"],
            ["F1 Weighted Ensemble", "629.89", "142.57", "6.19%", "0.8214",
             "166.77", "94.70", "4.36%"],
            ["F2 Ridge (RPM)", "656.23", "176.94", "7.30%", "0.8151",
             "223.65", "127.59", "5.42%"],
            ["F2 LightGBM (Huber)", "635.54", "114.94", "4.95%", "0.8266",
             "173.76", "65.02", "2.99%"],
            ["F2 XGBoost (L1)", "636.06", "117.10", "5.03%", "0.8263",
             "175.51", "67.21", "3.09%"],
            ["F2 HistGradBoost (L1)", "637.29", "123.96", "5.51%", "0.8256",
             "178.74", "74.09", "3.57%"],
            ["F2 Weighted Ensemble", "635.86", "116.65", "5.04%", "0.8264",
             "174.60", "66.74", "3.09%"],
            ["Mean Ridge (RPM)", "683.44", "265.73", "11.17%", "0.79",
             "312.36", "218.69", "9.25%"],
            ["Mean LightGBM (Huber)", "632.32", "127.48", "5.52%", "0.82",
             "169.00", "78.57", "3.63%"],
            ["Mean XGBoost (L1)", "634.24", "134.16", "5.75%", "0.82",
             "176.15", "85.34", "3.87%"],
            ["Mean HistGradBoost", "633.86", "132.30", "5.84%", "0.82",
             "172.60", "83.38", "3.96%"],
            ["Mean Ensemble", "632.88", "129.61", "5.62%", "0.82",
             "170.68", "80.72", "3.72%"],
        ],
        [2.00, 0.74, 0.72, 0.72, 0.62, 0.80, 0.80, 0.80],
    )

    hdr(doc, "5. Final Model Architecture & Verification")
    txt(doc, (
        "src/train_and_predict.py trains a 9-model ensemble across 3 seeds "
        "(42, 1024, 2025) on all 48,000 labeled rows with 42 features: "
        "LightGBM Huber (0.45, alpha=0.15, 1,300 trees, lr=0.03), XGBoost "
        "L1 (0.35, 1,300 trees, lr=0.03, depth=7), and HistGradientBoosting "
        "L1 (0.20, 650 iters, lr=0.04). Periodic sin/cos calendar harmonics "
        "replace raw day-of-year so tree splits wrap smoothly into Dec."
    ))
    blt(doc, "validation_predictions.csv: ", (
        "12,000 rows, 0 nulls; min $169.38, median $1,967.60, "
        "mean $2,302.80, max $6,685.72."
    ))
    blt(doc, "december_chart_inputs.csv: ", (
        "31 rows (2025-12-01 to 2025-12-31); min $765.87, "
        "median $777.47, max $790.32."
    ))
    blt(doc, "Scorer verification: ", (
        "score.py validated both files and generated candidate_december.png "
        "(run under Python 3.14 due to a pandas 2.3 pd.date_range segfault "
        "on Python 3.15)."
    ))

    hdr(doc, "6. Fixed December 2025 Prediction Chart (score.py)")
    txt(doc, (
        "Generated directly by score.py for Lexington to Fort Wayne "
        "(360 mi, Dry Van, 32,000 lb) across December 1-31, 2025:"
    ))
    img = Path("scorer_results/candidate_december.png")
    if img.is_file():
        pi = doc.add_paragraph()
        pi.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pi.paragraph_format.space_before = Pt(4)
        pi.paragraph_format.space_after = Pt(2)
        pi.add_run().add_picture(str(img), width=Inches(6.5))
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        arial(cap.add_run(
            "Figure 1: Fixed December 2025 predicted rate (score.py)."
        ), sz=8.5, i=True)
    else:
        txt(doc, "[Missing: scorer_results/candidate_december.png]")

    out = Path("Freight_Rate_ML_Report.docx")
    doc.save(out)
    print(f"Created {out.resolve()}")


if __name__ == "__main__":
    main()
