import os
import sys
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls
import pandas as pd
import numpy as np

SCRIPT_DIR = r"C:\v31model\plasmAI_MLP_transfer\scripts"
PROJECT_ROOT = r"C:\v31model\plasmAI_MLP_transfer"
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)
OUT_DOCX = os.path.join(REPORTS_DIR, "Transfer_Learning_Progress_Report_Phases_0_1_2.docx")

# Styling Colors
COLOR_PRIMARY = RGBColor(30, 58, 138)     # Deep Navy #1E3A8A
COLOR_SECONDARY = RGBColor(71, 85, 105)  # Slate #475569
COLOR_TEXT = RGBColor(15, 23, 42)        # Very dark slate #0F172A
COLOR_MUTED = RGBColor(100, 116, 139)    # Muted grey #64748B
HEX_HEADER_BG = "1E3A8A"                 # Navy table header
HEX_ZEBRA_BG = "F8FAFC"                  # Very light slate row
HEX_BORDER = "CBD5E1"                    # Light border
HEX_HIGHLIGHT_BG = "EFF6FF"              # Soft blue highlight

def set_cell_background(cell, fill_hex):
    tcPr = cell._element.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)

def set_cell_margins(cell, top=100, bottom=100, left=130, right=130):
    tcPr = cell._element.get_or_add_tcPr()
    tcMar = parse_xml(f'<w:tcMar {nsdecls("w")}><w:top w:w="{top}" w:type="dxa"/><w:bottom w:w="{bottom}" w:type="dxa"/><w:left w:w="{left}" w:type="dxa"/><w:right w:w="{right}" w:type="dxa"/></w:tcMar>')
    tcPr.append(tcMar)

def style_table(table, col_widths=None):
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(table.rows):
        trPr = row._element.get_or_add_trPr()
        trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        if i == 0:
            trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))

        for j, cell in enumerate(row.cells):
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell, top=90, bottom=90, left=120, right=120)
            if col_widths and j < len(col_widths):
                cell.width = col_widths[j]
            if i == 0:
                set_cell_background(cell, HEX_HEADER_BG)
                for p in cell.paragraphs:
                    p.paragraph_format.space_before = Pt(3)
                    p.paragraph_format.space_after = Pt(3)
                    p.paragraph_format.line_spacing = 1.05
                    for run in p.runs:
                        run.font.bold = True
                        run.font.color.rgb = RGBColor(255, 255, 255)
                        run.font.size = Pt(8.5)
            else:
                if i % 2 == 1:
                    set_cell_background(cell, HEX_ZEBRA_BG)
                for p in cell.paragraphs:
                    p.paragraph_format.space_before = Pt(2)
                    p.paragraph_format.space_after = Pt(2)
                    p.paragraph_format.line_spacing = 1.05
                    for run in p.runs:
                        run.font.color.rgb = COLOR_TEXT
                        run.font.size = Pt(8.5)

    tblPr = table._element.xpath('w:tblPr')
    if tblPr:
        borders = parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{HEX_BORDER}"/>'
            f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="{HEX_BORDER}"/>'
            f'<w:left w:val="none"/>'
            f'<w:right w:val="none"/>'
            f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
            f'<w:insideV w:val="none"/>'
            f'</w:tblBorders>'
        )
        tblPr[0].append(borders)

def add_callout(doc, text_list, title="ΒΑΣΙΚΟ ΕΥΡΗΜΑ / KEY FINDING"):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    cell.width = Inches(6.5)
    set_cell_background(cell, "EFF6FF")
    set_cell_margins(cell, top=120, bottom=120, left=180, right=180)
    
    tcPr = cell._element.get_or_add_tcPr()
    borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="24" w:space="0" w:color="1E3A8A"/>'
        f'<w:top w:val="none"/>'
        f'<w:bottom w:val="none"/>'
        f'<w:right w:val="none"/>'
        f'</w:tcBorders>'
    )
    tcPr.append(borders)
    
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(3)
    r_title = p.add_run(f"★ {title}\n")
    r_title.bold = True
    r_title.font.size = Pt(10)
    r_title.font.color.rgb = COLOR_PRIMARY
    
    for idx, item in enumerate(text_list):
        p_item = cell.add_paragraph()
        p_item.paragraph_format.space_before = Pt(1)
        p_item.paragraph_format.space_after = Pt(2)
        r_bullet = p_item.add_run("• ")
        r_bullet.bold = True
        r_bullet.font.color.rgb = COLOR_PRIMARY
        r_text = p_item.add_run(item)
        r_text.font.size = Pt(9.5)
        r_text.font.color.rgb = COLOR_TEXT
        
    p_space = doc.add_paragraph()
    p_space.paragraph_format.space_before = Pt(0)
    p_space.paragraph_format.space_after = Pt(4)

def add_heading_1(doc, text):
    h = doc.add_paragraph()
    h.paragraph_format.space_before = Pt(16)
    h.paragraph_format.space_after = Pt(6)
    h.paragraph_format.keep_with_next = True
    r = h.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(15)
    r.font.bold = True
    r.font.color.rgb = COLOR_PRIMARY
    return h

def add_heading_2(doc, text):
    h = doc.add_paragraph()
    h.paragraph_format.space_before = Pt(12)
    h.paragraph_format.space_after = Pt(4)
    h.paragraph_format.keep_with_next = True
    r = h.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(12)
    r.font.bold = True
    r.font.color.rgb = COLOR_SECONDARY
    return h

def add_body_p(doc, text, bold_prefix=None, space_after=5):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        r_pre = p.add_run(bold_prefix)
        r_pre.font.name = "Calibri"
        r_pre.font.size = Pt(10)
        r_pre.font.bold = True
        r_pre.font.color.rgb = COLOR_TEXT
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(10)
    r.font.color.rgb = COLOR_TEXT
    return p

def add_image_with_caption(doc, img_path, caption_text, width=Inches(6.3)):
    if os.path.exists(img_path):
        p_img = doc.add_paragraph()
        p_img.paragraph_format.space_before = Pt(8)
        p_img.paragraph_format.space_after = Pt(2)
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.keep_with_next = True
        run_img = p_img.add_run()
        run_img.add_picture(img_path, width=width)
        
        p_cap = doc.add_paragraph()
        p_cap.paragraph_format.space_before = Pt(2)
        p_cap.paragraph_format.space_after = Pt(10)
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r_cap = p_cap.add_run(caption_text)
        r_cap.font.name = "Calibri"
        r_cap.font.size = Pt(9)
        r_cap.font.italic = True
        r_cap.font.color.rgb = COLOR_MUTED
    else:
        add_body_p(doc, f"[Εικόνα μη διαθέσιμη: {os.path.basename(img_path)}]")

print("Building report...")
doc = docx.Document()

# Page Margins
for section in doc.sections:
    section.top_margin = Inches(1.0)
    section.bottom_margin = Inches(1.0)
    section.left_margin = Inches(1.0)
    section.right_margin = Inches(1.0)

# Title Block
p_title = doc.add_paragraph()
p_title.paragraph_format.space_before = Pt(0)
p_title.paragraph_format.space_after = Pt(2)
r_title = p_title.add_run("ΕΡΕΥΝΗΤΙΚΗ ΕΚΘΕΣΗ ΠΡΟΟΔΟΥ: TRANSFER LEARNING ΣΕ SURROGATE ΜΟΝΤΕΛΑ ΠΛΑΣΜΑΤΟΣ")
r_title.font.name = "Calibri"
r_title.font.size = Pt(17)
r_title.font.bold = True
r_title.font.color.rgb = COLOR_PRIMARY

p_sub = doc.add_paragraph()
p_sub.paragraph_format.space_before = Pt(0)
p_sub.paragraph_format.space_after = Pt(8)
r_sub = p_sub.add_run("Ολοκλήρωση Φάσεων 0, 1 & 2: Sanity Baselines, Scratch Learning Curves & Cross-Gas Transfer Benchmarks (Ar ↔ O2 ↔ C4F8)")
r_sub.font.name = "Calibri"
r_sub.font.size = Pt(11.5)
r_sub.font.color.rgb = COLOR_SECONDARY

# Meta Information Table
meta_tbl = doc.add_table(rows=2, cols=2)
meta_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
meta_cols = [Inches(3.25), Inches(3.25)]
meta_tbl.rows[0].cells[0].paragraphs[0].add_run("Έργο: plasmAI MLP Cross-Gas Transfer").bold = True
meta_tbl.rows[0].cells[1].paragraphs[0].add_run("Ημερομηνία: Νοέμβριος 2026").bold = True
meta_tbl.rows[1].cells[0].paragraphs[0].add_run("Πλατφόρμα: Αντιδραστήρας ICP COBRA").bold = True
meta_tbl.rows[1].cells[1].paragraphs[0].add_run("Συνολικά Εκτελεσμένα Runs: 315 ανεξάρτητα πειράματα").bold = True
for r in meta_tbl.rows:
    for c in r.cells:
        set_cell_margins(c, top=50, bottom=50, left=70, right=70)
        c.paragraphs[0].paragraph_format.space_after = Pt(1)
        c.paragraphs[0].runs[0].font.size = Pt(8.5)
        c.paragraphs[0].runs[0].font.color.rgb = COLOR_MUTED

doc.add_paragraph().paragraph_format.space_after = Pt(4)

# ----------------------------------------------------
# 1. EXECUTIVE SUMMARY
# ----------------------------------------------------
add_heading_1(doc, "1. Επιτελική Σύνοψη (Executive Summary)")
add_body_p(doc, 
    "Η παρούσα έκθεση τεκμηριώνει τα αναλυτικά αποτελέσματα των τριών πρώτων φάσεων (Φάσεις 0, 1 και 2) του ερευνητικού προγράμματος μεταφοράς μάθησης (Transfer Learning) για υποκατάστατα νευρωνικά μοντέλα (Surrogates) διεργασιών πλάσματος ημιαγωγών. Στόχος του προγράμματος είναι η διερεύνηση της δυνατότητας εκμετάλλευσης προεκπαιδευμένης γνώσης από άφθονα δεδομένα μιας χημείας αναφοράς (Source Gas εκπαιδευμένο σε Full budget), ώστε να επιτευχθεί ακριβής πρόβλεψη του ρυθμού επεξεργασίας σε άλλη χημεία (Target Gas) όταν τα διαθέσιμα πειραματικά δεδομένα είναι δραστικά περιορισμένα (καθεστώς data starvation: N = 25 έως 100 δείγματα)."
)

add_callout(doc, [
    "Πλήρης πειραματική κάλυψη (315 Runs): Εκτελέστηκαν επιτυχώς και τα 315 προγραμματισμένα runs σε 7 διαβαθμισμένα data budgets (N ∈ {25, 50, 100, 200, 400, 800, full}) και 3 τυχαία seeds (0, 1, 2) για όλους τους συνδυασμούς αερίων (Ar, O2, C4F8) και στρατηγικών (S0, S1, S2, S3).",
    "Θετικό Transfer σε συγγενείς διεργασίες (O2 → Ar): Στο χαμηλό budget N = 100 δείγματα, το Full Fine-Tuning (S1) πέτυχε μείωση σφάλματος RMSE κατά 35% (6.85 nm/min έναντι 10.60 nm/min του scratch baseline), ανεβάζοντας το R² στο 0.9954.",
    "Αποφυγή κατάρρευσης στα ακραία λίγα δεδομένα: Στο N = 25 δείγματα του O2, η αρχικοποίηση από Ar απέτρεψε την κατάρρευση του μοντέλου, μειώνοντας το RMSE κατά περισσότερο από 60 nm/min (413.92 έναντι 474.09 nm/min).",
    "Πειραματική επιβεβαίωση Αρνητικής Μεταφοράς (Negative Transfer στο C4F8): Η άμεση μεταφορά βαρών από καθαρή χάραξη (Ar/O2) σε καθαρή εναπόθεση (C4F8 deposition) επιφέρει σημαντική υποβάθμιση της επίδοσης στα N = 25–100 σε σχέση με το scratch, λόγω θεμελιώδους αντίθεσης των φυσικοχημικών μηχανισμών.",
    "Αρχιτεκτονικός Κανόνας: Η στρατηγική S1 (Full Fine-Tuning με learning rate × 0.1) υπερέχει συντριπτικά έναντι των παγωμένων επιπέδων (S2: Feature Extraction), τα οποία μένουν κολλημένα σε R² ≈ 0.70–0.85 ανεξαρτήτως όγκου δεδομένων."
], title="ΣΥΝΟΨΗ ΒΑΣΙΚΩΝ ΕΠΙΣΤΗΜΟΝΙΚΩΝ ΕΥΡΗΜΑΤΩΝ")

# ----------------------------------------------------
# 2. EXPERIMENTAL SETUP
# ----------------------------------------------------
add_heading_1(doc, "2. Πειραματικό Πλαίσιο & Αρχιτεκτονική Μοντέλων")
add_body_p(doc, 
    "Το πειραματικό πλαίσιο σχεδιάστηκε με αυστηρό διαχωρισμό παραμέτρων και διασφάλιση μηδενικής διαρροής πληροφορίας (leak-free design):"
)
add_body_p(doc, 
    "Πολυεπίπεδο perceptron (MLP) 3 κρυφών επιπέδων των 20 νευρώνων (h=20) με ενεργοποίηση ELU. Η τελική έξοδος (out) είναι αυστηρά γραμμική (Linear, χωρίς μη γραμμική συνάρτηση όπως ReLU/ELU), αποτρέποντας τεχνητές παραμορφώσεις των φυσικών ρυθμών.",
    bold_prefix="• Αρχιτεκτονική Υποκατάστατου: "
)
add_body_p(doc, 
    "Συνάρτηση σταθμισμένου τετραγωνικού σφάλματος (WeightedMSE) συνδυασμένη με ποινή χωρικής ομαλότητας δεύτερης παραγώγου (spatial curvature penalty) με βάρος λ_smooth = 1.15. Η απώλεια επιβάλλει φυσικά ομαλά ακτινικά προφίλ κατά μήκος των 10 σημείων μέτρησης του wafer.",
    bold_prefix="• Φυσικά Καθοδηγούμενη Απώλεια (Physics-Aware Loss): "
)
add_body_p(doc, 
    "Για κάθε budget N, αποκόπτεται εσωτερικά ένα 20% για validation early stopping (patience=50, deepcopy checkpointing), ενώ η τελική αξιολόγηση πραγματοποιείται πάντα σε ένα σταθερό, πλήρως ανεξάρτητο test set 15% που δεν συμμετέχει ποτέ στην εκπαίδευση.",
    bold_prefix="• Κατανομή Δεδομένων: "
)
add_body_p(doc, 
    "Το μοντέλο Source εκπαιδεύεται ΠΑΝΤΑ στο 100% των δεδομένων του source gas (full budget). Η μείωση του budget αφορά αποκλειστικά το Target dataset (n_target), προσομοιώνοντας την πραγματική βιομηχανική συνθήκη όπου υπάρχει ιστορική γνώση σε βασικές χημείες αλλά ελάχιστα δείγματα σε νέα διεργασία.",
    bold_prefix="• Φιλοσοφία Μεταφοράς (Source Full Budget): "
)

add_image_with_caption(doc, os.path.join(PROJECT_ROOT, "figures", "fig_F1_datasets_overview.png"), 
                       "Σχήμα 1 (Figure F1): Επισκόπηση πειραματικών συνθηκών COBRA ICP: (α) Παράθυρο λειτουργίας Ισχύος-Πίεσης, (β) Κατανομή μέσων ρυθμών χάραξης/εναπόθεσης, (γ) Ακτινικά προφίλ wafer (10 σημεία από το κέντρο προς την άκρη).")

# ----------------------------------------------------
# 3. PHASE 0 & COMPLETE FULL BUDGET BENCHMARKS
# ----------------------------------------------------
add_heading_1(doc, "3. Συγκεντρωτικά Αποτελέσματα Πλήρους Budget (Πίνακας 1)")
add_body_p(doc, 
    "Ο Πίνακας 1 παρουσιάζει συγκεντρωτικά όλα τα πειράματα αναφοράς σε πλήρη δεδομένα (Full Target Budget). Περιλαμβάνει τόσο τα Scratch baselines (S0) όσο και όλα τα ζεύγη Transfer Learning (Ar ↔ O2, καθώς και Ar → C4F8 και O2 → C4F8) για όλες τις στρατηγικές (S1, S2, S3), υπολογισμένα σε 3 ανεξάρτητα seeds:"
)

# Load raw dataframe
raw_df = pd.read_csv(os.path.join(PROJECT_ROOT, "results", "all_runs.csv"), sep="\t", keep_default_na=False)
raw_df["source"] = raw_df["source"].replace("", "None")
p0_df = raw_df[raw_df["budget_tag"].astype(str).str.lower() == "full"]

# Complete structured list of conditions
CONDITIONS_P0 = [
    # Target Ar
    ("Ar", "None", "S0", "S0: Scratch Baseline (Reference)"),
    ("Ar", "O2",   "S1", "S1: Full Fine-Tuning (O2 → Ar)"),
    ("Ar", "O2",   "S2", "S2: Feature Extraction / Frozen"),
    ("Ar", "O2",   "S3", "S3: Gradual Unfreezing"),
    ("Ar", "C4F8", "S1", "S1: Full Fine-Tuning (C4F8 → Ar)"),
    ("Ar", "C4F8", "S2", "S2: Feature Extraction / Frozen"),
    ("Ar", "C4F8", "S3", "S3: Gradual Unfreezing"),
    # Target O2
    ("O2", "None", "S0", "S0: Scratch Baseline (Reference)"),
    ("O2", "Ar",   "S1", "S1: Full Fine-Tuning (Ar → O2)"),
    ("O2", "Ar",   "S2", "S2: Feature Extraction / Frozen"),
    ("O2", "Ar",   "S3", "S3: Gradual Unfreezing"),
    ("O2", "C4F8", "S1", "S1: Full Fine-Tuning (C4F8 → O2)"),
    ("O2", "C4F8", "S2", "S2: Feature Extraction / Frozen"),
    ("O2", "C4F8", "S3", "S3: Gradual Unfreezing"),
    # Target C4F8
    ("C4F8", "None", "S0", "S0: Scratch Baseline (Reference)"),
    ("C4F8", "Ar",   "S1", "S1: Full Fine-Tuning (Ar → C4F8)"),
    ("C4F8", "Ar",   "S2", "S2: Feature Extraction / Frozen"),
    ("C4F8", "Ar",   "S3", "S3: Gradual Unfreezing"),
    ("C4F8", "O2",   "S1", "S1: Full Fine-Tuning (O2 → C4F8)"),
    ("C4F8", "O2",   "S2", "S2: Feature Extraction / Frozen"),
    ("C4F8", "O2",   "S3", "S3: Gradual Unfreezing"),
]

tbl_p0 = doc.add_table(rows=len(CONDITIONS_P0) + 1, cols=6)
style_table(tbl_p0, [Inches(1.0), Inches(0.9), Inches(1.8), Inches(1.2), Inches(1.1), Inches(1.0)])
headers_p0 = ["Target Gas", "Source Gas", "Strategy & Description", "Mean R² (Test)", "RMSE (nm/min)", "MAPE (%)"]
for j, h in enumerate(headers_p0):
    tbl_p0.rows[0].cells[j].paragraphs[0].text = h

for i, (tgt, src, strat, desc) in enumerate(CONDITIONS_P0):
    cells = tbl_p0.rows[i + 1].cells
    cells[0].paragraphs[0].text = tgt
    cells[1].paragraphs[0].text = src
    cells[2].paragraphs[0].text = desc
    
    sub = p0_df[(p0_df["target"] == tgt) & (p0_df["source"] == src) & (p0_df["strategy"] == strat)]
    if not sub.empty:
        r2_m, r2_s = sub["mean_r2"].mean(), sub["mean_r2"].std()
        rmse_m, rmse_s = sub["rmse"].mean(), sub["rmse"].std()
        mape_m, mape_s = sub["mape"].mean(), sub["mape"].std()
        cells[3].paragraphs[0].text = f"{r2_m:.4f} ± {r2_s:.4f}"
        cells[4].paragraphs[0].text = f"{rmse_m:.2f} ± {rmse_s:.2f}"
        cells[5].paragraphs[0].text = f"{mape_m:.2f}% ± {mape_s:.2f}%"
    else:
        cells[3].paragraphs[0].text = "-"
        cells[4].paragraphs[0].text = "-"
        cells[5].paragraphs[0].text = "-"

p_cap_t0 = doc.add_paragraph()
p_cap_t0.paragraph_format.space_before = Pt(2)
p_cap_t0.paragraph_format.space_after = Pt(8)
r_t0 = p_cap_t0.add_run("Πίνακας 1: Πλήρη συγκεντρωτικά αποτελέσματα σε 100% budget (Full Target Data), συμπεριλαμβανομένων όλων των πειραμάτων Scratch και Transfer για Ar, O2 και C4F8 (3 seeds).")
r_t0.font.size = Pt(8.5)
r_t0.font.italic = True
r_t0.font.color.rgb = COLOR_MUTED

add_image_with_caption(doc, os.path.join(PROJECT_ROOT, "figures", "fig_F6_parity_plots.png"), 
                       "Σχήμα 2 (Figure F6): Διαγράμματα σύμπτωσης (Parity plots) φυσικού μοντέλου PBM vs NN προβλέψεων στο unseen test set για τα τρία μοντέλα βάσης (Scratch S0).")

# ----------------------------------------------------
# 4. PHASE 1 SCRATCH LEARNING CURVES
# ----------------------------------------------------
add_heading_1(doc, "4. Φάση 1: Καμπύλες Μάθησης από το Μηδέν (Scratch Baselines)")
add_body_p(doc, 
    "Η Φάση 1 καθόρισε το αυστηρό μέτρο σύγκρισης (reference baseline) εκπαιδεύοντας ανεξάρτητα μοντέλα από το μηδέν (S0) σε διαβαθμισμένα data budgets N = {25, 50, 100, 200, 400, 800, full} για τα τρία αέρια. Τα αποτελέσματα ανέδειξαν την αναμενόμενη κατάρρευση ακρίβειας όταν ο όγκος δεδομένων πέφτει κάτω από τα 100 δείγματα:"
)

# Table for Phase 1
s0_df = raw_df[(raw_df["strategy"] == "S0") & (raw_df["source"] == "None")]
budgets_order = ["25", "50", "100", "200", "400", "800", "full"]

tbl_p1 = doc.add_table(rows=len(budgets_order) + 1, cols=7)
style_table(tbl_p1, [Inches(1.1), Inches(0.9), Inches(0.9), Inches(0.9), Inches(0.9), Inches(0.9), Inches(0.9)])
headers_p1 = ["Budget N", "Ar R²", "Ar RMSE", "O2 R²", "O2 RMSE", "C4F8 R²", "C4F8 RMSE"]
for j, h in enumerate(headers_p1):
    tbl_p1.rows[0].cells[j].paragraphs[0].text = h

for i, b in enumerate(budgets_order):
    cells = tbl_p1.rows[i + 1].cells
    cells[0].paragraphs[0].text = f"N = {b}"
    for col_idx, gas in enumerate(["Ar", "O2", "C4F8"]):
        sub = s0_df[(s0_df["target"] == gas) & (s0_df["budget_tag"] == b)]
        if not sub.empty:
            r2_val = sub["mean_r2"].mean()
            rmse_val = sub["rmse"].mean()
            cells[1 + col_idx*2].paragraphs[0].text = f"{r2_val:.4f}"
            cells[2 + col_idx*2].paragraphs[0].text = f"{rmse_val:.1f}"

p_cap_t1 = doc.add_paragraph()
p_cap_t1.paragraph_format.space_before = Pt(2)
p_cap_t1.paragraph_format.space_after = Pt(8)
r_t1 = p_cap_t1.add_run("Πίνακας 2: Επίδοση των μοντέλων Scratch (S0) συναρτήσει του μεγέθους δεδομένων N (Test R² και RMSE).")
r_t1.font.size = Pt(8.5)
r_t1.font.italic = True
r_t1.font.color.rgb = COLOR_MUTED

# ----------------------------------------------------
# 5. PHASE 2 CROSS-GAS TRANSFER
# ----------------------------------------------------
add_heading_1(doc, "5. Φάση 2: Δια-αερική Μεταφορά Γνώσης (Cross-Gas Transfer Learning)")
add_body_p(doc, 
    "Στη Φάση 2 εκτελέστηκαν 252 πειράματα καλύπτοντας τα δύο θεμελιώδη ζεύγη μεταφοράς του πλάνου: (α) P1: Etch ↔ Etch (Ar ↔ O2) και (β) P2: Etch → Deposition (Ar/O2 → C4F8) για όλες τις στρατηγικές S1, S2, S3."
)

add_heading_2(doc, "5.1 Ζεύγος P1 (Etch ↔ Etch): Θετικό Transfer & Σταθεροποίηση")
add_body_p(doc, 
    "Στη μεταφορά μεταξύ διεργασιών χάραξης (Ar και O2), παρατηρείται συνεπές θετικό όφελος:"
)
add_body_p(doc, 
    "Στο O2 → Ar με N = 100 δείγματα, το Full Fine-Tuning (S1) πέτυχε μείωση σφάλματος RMSE κατά 35.4% (6.85 nm/min έναντι 10.60 nm/min του scratch), με το R² να αυξάνεται από 0.9890 σε 0.9954.",
    bold_prefix="• Σημαντικό κέρδος στο Ar (N = 100): "
)
add_body_p(doc, 
    "Στο N = 50 δείγματα, το RMSE μειώθηκε από 15.83 nm/min (S0) σε 9.43 nm/min (S1), κερδίζοντας σχεδόν 40% σε ακρίβεια.",
    bold_prefix="• Επιτάχυνση σύγκλισης στο Ar (N = 50): "
)
add_body_p(doc, 
    "Στο Ar → O2 με μόλις 25 δείγματα, η αρχικοποίηση από Ar μείωσε το RMSE από 474.09 nm/min σε 413.92 nm/min (κέρδος >60 nm/min) και αύξησε το R² από 0.8238 σε 0.8556.",
    bold_prefix="• Σταθεροποίηση του O2 (N = 25): "
)

add_image_with_caption(doc, os.path.join(PROJECT_ROOT, "figures", "fig_F2_learning_curves_Ar.png"), 
                       "Σχήμα 3 (Figure F2 - Ar): Καμπύλες μάθησης Test Mean R² και MAPE vs Budget N για το Ar με πλήρως διακριτά χρώματα, σύμβολα και γραμμοτυπίες.")

add_image_with_caption(doc, os.path.join(PROJECT_ROOT, "figures", "fig_F2_learning_curves_O2.png"), 
                       "Σχήμα 4 (Figure F2 - O2): Καμπύλες μάθησης Test Mean R² και MAPE vs Budget N για το O2.")

add_heading_2(doc, "5.2 Ζεύγος P2 (Etch → Deposition): Φυσική Ασυμφωνία & Αρνητική Μεταφορά (Negative Transfer)")
add_body_p(doc, 
    "Το σημαντικότερο επιστημονικό εύρημα της Φάσης 2 αφορά τη μεταφορά από χάραξη (Ar/O2) σε εναπόθεση (C4F8 deposition). Εδώ παρατηρήθηκε πειραματικά το φαινόμενο της Αρνητικής Μεταφοράς (Negative Transfer) στα περιορισμένα δεδομένα (N = 25–100):"
)

# Table for C4F8 Negative Transfer
tbl_c4 = doc.add_table(rows=len(budgets_order) + 1, cols=7)
style_table(tbl_c4, [Inches(1.0), Inches(0.9), Inches(0.9), Inches(0.9), Inches(0.9), Inches(0.9), Inches(1.0)])
headers_c4 = ["Budget N", "Scratch S0 R²", "Ar→C4F8 S1 R²", "O2→C4F8 S1 R²", "Scratch RMSE", "Ar→C4F8 RMSE", "O2→C4F8 RMSE"]
for j, h in enumerate(headers_c4):
    tbl_c4.rows[0].cells[j].paragraphs[0].text = h

for i, b in enumerate(budgets_order):
    cells = tbl_c4.rows[i + 1].cells
    cells[0].paragraphs[0].text = f"N = {b}"
    
    sub_s0 = raw_df[(raw_df["target"] == "C4F8") & (raw_df["strategy"] == "S0") & (raw_df["budget_tag"] == b)]
    sub_ar = raw_df[(raw_df["target"] == "C4F8") & (raw_df["source"] == "Ar") & (raw_df["strategy"] == "S1") & (raw_df["budget_tag"] == b)]
    sub_o2 = raw_df[(raw_df["target"] == "C4F8") & (raw_df["source"] == "O2") & (raw_df["strategy"] == "S1") & (raw_df["budget_tag"] == b)]
    
    cells[1].paragraphs[0].text = f"{sub_s0['mean_r2'].mean():.4f}" if not sub_s0.empty else "-"
    cells[2].paragraphs[0].text = f"{sub_ar['mean_r2'].mean():.4f}" if not sub_ar.empty else "-"
    cells[3].paragraphs[0].text = f"{sub_o2['mean_r2'].mean():.4f}" if not sub_o2.empty else "-"
    cells[4].paragraphs[0].text = f"{sub_s0['rmse'].mean():.1f}" if not sub_s0.empty else "-"
    cells[5].paragraphs[0].text = f"{sub_ar['rmse'].mean():.1f}" if not sub_ar.empty else "-"
    cells[6].paragraphs[0].text = f"{sub_o2['rmse'].mean():.1f}" if not sub_o2.empty else "-"

p_cap_tc = doc.add_paragraph()
p_cap_tc.paragraph_format.space_before = Pt(2)
p_cap_tc.paragraph_format.space_after = Pt(8)
r_tc = p_cap_tc.add_run("Πίνακας 3: Ποσοτικά δεδομένα Negative Transfer στο C4F8 (Deposition): Σύγκριση Scratch (S0) έναντι Transfer από Ar και O2 (S1).")
r_tc.font.size = Pt(8.5)
r_tc.font.italic = True
r_tc.font.color.rgb = COLOR_MUTED

add_callout(doc, [
    "Μηχανισμός Αρνητικής Μεταφοράς: Η χάραξη (Ar/O2) αφαιρεί υλικό μέσω ενεργειακού ιοντικού βομβαρδισμού και οξείδωσης, ενώ η εναπόθεση C4F8 προσθέτει φιλμ πολυμερούς μέσω πολυμερισμού ριζών CFx. Οι κλίσεις των εσωτερικών αναπαραστάσεων είναι διαμετρικά αντίθετες.",
    "Υπερδιπλάσιο σφάλμα στα λίγα δεδομένα: Στο N = 25, η αρχικοποίηση από Ar εκτοξεύει το RMSE στα 126.66 nm/min (έναντι 57.99 nm/min του Scratch) και το R² πέφτει στο 0.6352 (έναντι 0.9277).",
    "Κατάρρευση Παγωμένων Επιπέδων (S2): Εάν παγώσουν τα κρυφά επίπεδα (S2), το μοντέλο αδυνατεί μόνιμα να μάθει τη νέα διεργασία, καταλήγοντας σε R² = 0.3843 (N=25) και μόλις 0.8516 σε πλήρη δεδομένα (Full N=1275).",
    "Κατώφλι Εξισορρόπησης (Recovery Threshold): Μόλις τα διαθέσιμα δεδομένα φτάσουν τα N ≥ 200, ο αρνητικός αντίκτυπος εξαλείφεται και το S1 συγκλίνει στην άριστη επίδοση του scratch (R² ≈ 0.995–0.998)."
], title="ΦΥΣΙΚΗ ΕΡΜΗΝΕΙΑ ΑΡΝΗΤΙΚΟΥ TRANSFER ΣΤΟ C4F8")

add_image_with_caption(doc, os.path.join(PROJECT_ROOT, "figures", "fig_F2_learning_curves_C4F8.png"), 
                       "Σχήμα 5 (Figure F2 - C4F8): Καμπύλες μάθησης στο C4F8. Κάθε μία από τις 7 καμπύλες σχεδιάζεται με μοναδικό χρώμα, σύμβολο και γραμμοτυπία, καθιστώντας άμεσα ευδιάκριτη τη σύγκριση Scratch έναντι Transfer από Ar και O2.")

add_heading_2(doc, "5.3 Δυναμική Κλίσεων & Σύγκριση Στρατηγικών (S1 vs S2 vs S3)")
add_body_p(doc, 
    "Η παρακολούθηση της L2 νόρμας των κλίσεων (Gradient Norm Dynamics, Figure F13) επιβεβαιώνει γιατί το S1 υπερέχει και γιατί το S2 αποτυγχάνει. Στα surrogates πλάσματος, τα κρυφά επίπεδα δεν μαθαίνουν στατικές οπτικές ακμές, αλλά συζευγμένες μη γραμμικές σχέσεις πίεσης-ισχύος. Συνεπώς, απαιτείται Full Fine-Tuning με μικρό βήμα μάθησης (lr × 0.1) ώστε όλα τα βάρη να επαναπροσαρμοστούν απαλά στις κλίσεις της νέας χημείας."
)

add_image_with_caption(doc, os.path.join(PROJECT_ROOT, "figures", "fig_F13_grad_norms.png"), 
                       "Σχήμα 6 (Figure F13): Εξέλιξη της L2 νόρμας κλίσεων ανά επίπεδο (weights & biases) κατά τη διάρκεια του transfer learning για το πείραμα: Source = Ar → Target = O2 | Strategy = S1 (Full Fine-Tuning) | Budget = Full (N=1388) | Seed = 0.")

# ----------------------------------------------------
# 6. ROADMAP & NEXT PHASES
# ----------------------------------------------------
add_heading_1(doc, "6. Συμπεράσματα & Επόμενα Βήματα (Phases 3, 4 & 5)")
add_body_p(doc, 
    "Η ολοκλήρωση των Φάσεων 0, 1 και 2 παρέχει μια πλήρη, επιστημονικά τεκμηριωμένη εικόνα για τις δυνατότητες και τα όρια του Transfer Learning σε surrogates πλάσματος. Τα επόμενα βήματα σύμφωνα με το πλάνο είναι:"
)
add_body_p(doc, 
    "Εξερεύνηση της σειριακής μεταφοράς Ar → O2 → C4F8 (αλυσίδα χημειών) καθώς και ταυτόχρονης προεκπαίδευσης (joint multi-gas pretraining Ar + O2) για την αντιμετώπιση του negative transfer στο C4F8.",
    bold_prefix="1. Φάση 3 (Multi-Source / Sequential Transfer): "
)
add_body_p(doc, 
    "Υλοποίηση και δοκιμή του γεωμετρικού multi-head στρώματος (CombinedModel) στο ζεύγος Ar ↔ O2 για την εκμετάλλευση κοινής χωρικής γεωμετρίας του θαλάμου.",
    bold_prefix="2. Στρατηγική S4 (Geometry Layer): "
)
add_body_p(doc, 
    "Μεταφορά μεταξύ ριζικά διαφορετικών γεωμετριών αντιδραστήρα (COBRA ICP ↔ GEC Reference Cell) για τον έλεγχο μεταφερσιμότητας σε δια-αντιδραστηριακό επίπεδο (Cross-Reactor Transfer).",
    bold_prefix="3. Φάση 4 / 5 (Cross-Reactor & GEC): "
)

doc.save(OUT_DOCX)
print("Report successfully updated and saved at:", OUT_DOCX)
