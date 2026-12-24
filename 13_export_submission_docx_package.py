#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将《The Lancet Digital Health》/《NEJM AI》全套英文投稿 Markdown 文稿编译为出版级 Word (.docx) 投稿包：
  1. 自动将 LaTeX 数学公式、希腊字母、文献引用上标 ($^{1,2}$)、科学计数法幂 ($10^{-12}$) 与下标 ($t_0, \text{RD}_{28}, C_{\max}$)
     解析为 Word 原生上下标 (superscript/subscript) 与学术 Unicode 符号，零裸 LaTeX 残留；
  2. 自动将所有 Markdown 表格渲染为标准医学顶刊【学术三线表 (Three-Line Academic Tables)】(顶底 1.5pt 实线、表头下 0.75pt 实线、零竖线) 并支持跨页重复表头；
  3. 在主稿 Figure Legends 对应图注上方自动居中嵌入 6.5 英寸宽的 600-DPI 高清 Figure 1 - Figure 4 大图，并自动剥离本地 file:/// 辅助链接；
  4. 导出后自动扫描全部生成的 .docx 段落与表格单元格，验证零 `file:///`、零 `\text{`、零 `$$` 残留。
"""

import re
from pathlib import Path
from typing import Dict, List, Tuple

import docx
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

PROJECT_DIR = Path(__file__).resolve().parent
MS_DIR = PROJECT_DIR / "manuscript"
FIG_DIR = MS_DIR / "figures"
OUT_DOCX_DIR = MS_DIR / "docx_submission_package"


# ==============================================================================
# 1. XML 辅助：学术三线表边框、表头跨页重复与页码脚标
# ==============================================================================
def set_three_line_table_borders(table) -> None:
    """设置标准学术三线表：表顶 12 (1.5pt)、表底 12 (1.5pt)、首行表头底线 6 (0.75pt)，其余全无边框"""
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f"""
        <w:tblBorders {nsdecls("w")}>
            <w:top w:val="single" w:sz="12" w:space="0" w:color="111111"/>
            <w:bottom w:val="single" w:sz="12" w:space="0" w:color="111111"/>
            <w:left w:val="none"/>
            <w:right w:val="none"/>
            <w:insideH w:val="none"/>
            <w:insideV w:val="none"/>
        </w:tblBorders>
        """
    )
    for child in list(tblPr):
        if child.tag.endswith("tblBorders"):
            tblPr.remove(child)
    tblPr.append(borders)

    if len(table.rows) > 0:
        hdr_row = table.rows[0]
        trPr = hdr_row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:tblHeader"))
        for cell in hdr_row.cells:
            tcPr = cell._tc.get_or_add_tcPr()
            cb = parse_xml(
                f"""
                <w:tcBorders {nsdecls("w")}>
                    <w:top w:val="single" w:sz="12" w:space="0" w:color="111111"/>
                    <w:bottom w:val="single" w:sz="6" w:space="0" w:color="222222"/>
                    <w:left w:val="none"/>
                    <w:right w:val="none"/>
                </w:tcBorders>
                """
            )
            tcPr.append(cb)
            shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="F4F6F7"/>')
            tcPr.append(shd)


def set_cell_margins(cell, top=60, bottom=60, left=80, right=80) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def add_page_number_footer(doc: Document, running_title: str) -> None:
    for section in doc.sections:
        header = section.header
        hp = header.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hrun = hp.add_run(running_title)
        hrun.font.name = "Times New Roman"
        hrun.font.size = Pt(8.5)
        hrun.font.italic = True
        hrun.font.color.rgb = RGBColor(0x5D, 0x6D, 0x7E)

        footer = section.footer
        fp = footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r1 = fp.add_run("Page ")
        r1.font.name = "Times New Roman"
        r1.font.size = Pt(9)
        fldSimple = OxmlElement("w:fldSimple")
        fldSimple.set(qn("w:instr"), "PAGE")
        fp._p.append(fldSimple)


# ==============================================================================
# 2. LaTeX 数学表达式与上下标深度净化器 -> 带原生上下标标记的中间 token 流
#    使用内部私有定界符 \x01SUP:... \x02 与 \x01SUB:... \x02 承载 Word 原生上下标
# ==============================================================================
LATEX_SYMBOL_MAP = [
    (r"\\text\{--\}|--", "–"),
    (r"\\widehat\{\\Delta\\mathbf\{y\}\}", "Δŷ"),
    (r"\\widehat\{\\Delta y\}", "Δŷ"),
    (r"\\overline\{\\Delta y\}", "mean(Δy)"),
    (r"\\bar\{\\mathbf\{x\}\}", "x̄"),
    (r"\\bar\{Z\}", "Z̄"),
    (r"\\mathbf\{r\}", "r"),
    (r"\\mathbf\{c\}", "c"),
    (r"\\hat\{\\theta\}", "θ̂"),
    (r"\\hat\{\\tau\}", "τ̂"),
    (r"\\alpha\^\*", "α*"),
    (r"\\alpha", "α"),
    (r"\\beta", "β"),
    (r"\\gamma", "γ"),
    (r"\\Delta", "Δ"),
    (r"\\theta", "θ"),
    (r"\\rho", "ρ"),
    (r"\\sigma", "σ"),
    (r"\\tau", "τ"),
    (r"\\mu", "μ"),
    (r"\\pi", "π"),
    (r"\\eta", "η"),
    (r"\\le\b|\\leq\b", "≤"),
    (r"\\ge\b|\\geq\b", "≥"),
    (r"\\approx\b", "≈"),
    (r"\\times\b", "×"),
    (r"\\cdot\b", "·"),
    (r"\\to\b|\\rightarrow\b", "→"),
    (r"\\cap\b", "∩"),
    (r"\\in\b", "∈"),
    (r"\\propto\b", "∝"),
    (r"\\sum", "∑"),
    (r"\\prod", "∏"),
    (r"\\dots\b|\\ldots\b", "…"),
    (r"\\max\b", "max"),
    (r"\\min\b", "min"),
    (r"\\cos\b", "cos"),
    (r"\\exp\b", "exp"),
    (r"\\log\b", "log"),
    (r"\\ln\b", "ln"),
    (r"\\Pr\b", "Pr"),
    (r"\\%", "%"),
    (r"\\!|\\,|\\;|\\quad", " "),
    (r"\\left|\\right", ""),
]


def clean_math_inner(expr: str) -> str:
    s = expr.strip()
    # 先反复展开 \text{...} 与 \mathrm{...}
    for _ in range(4):
        s = re.sub(r"\\(?:text|mathrm|mathbf)\{([^{}]*)\}", r"\1", s)
    for pat, rep in LATEX_SYMBOL_MAP:
        s = re.sub(pat, rep, s)
    # 处理上标 ^{...} 或 ^x (使用合法 XML Unicode 书名括号定界，绝不触发 lxml 控制字符异常)
    s = re.sub(r"\^\{([^{}]+)\}", lambda m: f"⟪SUP:{m.group(1)}⟫", s)
    s = re.sub(r"\^([0-9+\-*a-zA-Z])", lambda m: f"⟪SUP:{m.group(1)}⟫", s)
    # 处理下标 _{...} 或 _x
    s = re.sub(r"_\{([^{}]+)\}", lambda m: f"⟪SUB:{m.group(1)}⟫", s)
    s = re.sub(r"_([0-9a-zA-Z])", lambda m: f"⟪SUB:{m.group(1)}⟫", s)
    # 清除残余花括号与反斜杠
    s = s.replace("{", "").replace("}", "").replace("\\", "")
    s = re.sub(r" {2,}", " ", s)
    return s.strip()


def preprocess_markdown_line(text: str) -> str:
    # 1. 将 Markdown 链接 [label](url) 优雅转换：本地 file:/// 仅保留 label；外部 https 保留 label (url) 或 label
    def repl_link(m):
        lbl, url = m.group(1), m.group(2)
        if url.startswith("file:///"):
            return lbl
        if lbl == url or url in lbl:
            return lbl
        return f"{lbl} ({url})"

    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", repl_link, text)
    # 2. 处理文献引用形如 $^{1,2}$ 或 $^{17\text{--}20}$
    s = re.sub(r"\$\^\{([^$]+)\}\$", lambda m: f"⟪SUP:{clean_math_inner(m.group(1))}⟫", s)
    # 3. 处理行内 $...$ 数学模式
    s = re.sub(r"\$([^$]+)\$", lambda m: clean_math_inner(m.group(1)), s)
    # 4. 转换转义星号 \* -> *
    s = s.replace(r"\*", "*")
    return s


def append_formatted_runs(paragraph, raw_text: str, base_font_size: float = 11.0, default_bold: bool = False, default_italic: bool = False) -> None:
    """支持 **bold**、*italic*、`code` 以及 \x01SUP:...\x02 / \x01SUB:...\x02 原生上下标的复合解析器"""
    text = preprocess_markdown_line(raw_text)
    # 先按 **bold** / *italic* / `code` 切分外层样式
    token_pattern = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")
    pos = 0
    for m in token_pattern.finditer(text):
        if m.start() > pos:
            _emit_sup_sub_runs(paragraph, text[pos:m.start()], base_font_size, default_bold, default_italic)
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            _emit_sup_sub_runs(paragraph, tok[2:-2], base_font_size, True, default_italic)
        elif tok.startswith("*") and tok.endswith("*"):
            _emit_sup_sub_runs(paragraph, tok[1:-1], base_font_size, default_bold, True)
        elif tok.startswith("`") and tok.endswith("`"):
            _emit_sup_sub_runs(paragraph, tok[1:-1], base_font_size, default_bold, default_italic)
        pos = m.end()
    if pos < len(text):
        _emit_sup_sub_runs(paragraph, text[pos:], base_font_size, default_bold, default_italic)


def _emit_sup_sub_runs(paragraph, segment: str, font_size: float, is_bold: bool, is_italic: bool) -> None:
    sub_pat = re.compile(r"⟪(SUP|SUB):([^⟪⟫]*)⟫")
    # 若存在双层嵌套上下标，先展开内层为洁净文本
    while True:
        nested = re.search(r"⟪(SUP|SUB):([^⟪⟫]*⟪(?:SUP|SUB):[^⟪⟫]*⟫[^⟪⟫]*)⟫", segment)
        if not nested:
            break
        cleaned_inner = re.sub(r"⟪(?:SUP|SUB):([^⟪⟫]*)⟫", r"\1", nested.group(2))
        segment = segment[:nested.start()] + f"⟪{nested.group(1)}:{cleaned_inner}⟫" + segment[nested.end():]
    pos = 0
    for m in sub_pat.finditer(segment):
        if m.start() > pos:
            r = paragraph.add_run(segment[pos:m.start()].replace("⟪", "").replace("⟫", ""))
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size)
            r.bold = is_bold
            r.italic = is_italic
        kind, content = m.group(1), m.group(2).replace("⟪", "").replace("⟫", "")
        r = paragraph.add_run(content)
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_size)
        r.bold = is_bold
        r.italic = is_italic
        if kind == "SUP":
            r.font.superscript = True
        else:
            r.font.subscript = True
        pos = m.end()
    if pos < len(segment):
        r = paragraph.add_run(segment[pos:].replace("⟪", "").replace("⟫", ""))
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_size)
        r.bold = is_bold
        r.italic = is_italic


# ==============================================================================
# 3. Markdown 全文档 -> Word (.docx) 结构化编译器
# ==============================================================================
FIGURE_PNG_MAP = {
    "Figure 1:": FIG_DIR / "Figure1_Micro_VirtualCell_and_Blinded_Gate.png",
    "Figure 2:": FIG_DIR / "Figure2_Transcriptomic_Anchoring_and_11Trial_Panorama.png",
    "Figure 3:": FIG_DIR / "Figure3_Propofol_vs_Midazolam_TTE_and_MLR_HTE.png",
    "Figure 4:": FIG_DIR / "Figure4_Sensitivity_StressTest_and_MENDS2_Triangle.png",
}


def render_markdown_table(doc: Document, table_lines: List[str]) -> None:
    parsed_rows = []
    for idx, tl in enumerate(table_lines):
        cells = [c.strip() for c in tl.strip().strip("|").split("|")]
        # 跳过对齐分隔行 | :--- | :---: |
        if idx == 1 and all(re.match(r"^:?-{2,}:?$", c.replace(" ", "")) for c in cells if c):
            continue
        parsed_rows.append(cells)

    if not parsed_rows:
        return
    n_cols = max(len(r) for r in parsed_rows)
    tbl = doc.add_table(rows=len(parsed_rows), cols=n_cols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = True

    font_sz = 7.6 if n_cols >= 8 else (8.2 if n_cols >= 5 else 8.8)

    for r_idx, row_cells in enumerate(parsed_rows):
        row_obj = tbl.rows[r_idx]
        trPr = row_obj._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        for c_idx in range(n_cols):
            txt = row_cells[c_idx] if c_idx < len(row_cells) else ""
            cell = row_obj.cells[c_idx]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell, top=48, bottom=48, left=65, right=65)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.line_spacing = 1.05
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx <= 1 or n_cols <= 3 else WD_ALIGN_PARAGRAPH.CENTER
            append_formatted_runs(p, txt, base_font_size=font_sz, default_bold=(r_idx == 0))

    set_three_line_table_borders(tbl)
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)


def compile_markdown_to_docx(md_path: Path, docx_path: Path, running_title: str, embed_figures: bool = False) -> None:
    doc = Document()
    for s in doc.sections:
        s.top_margin = Inches(0.85)
        s.bottom_margin = Inches(0.85)
        s.left_margin = Inches(0.85)
        s.right_margin = Inches(0.85)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(11)

    add_page_number_footer(doc, running_title)

    lines = md_path.read_text(encoding="utf-8").splitlines()
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # 过滤仅供聊天界面点击的本地图片路径提示行 *(Files: [Figure1...)*
        if stripped.startswith("*(Files:") and "Figure" in stripped:
            i += 1
            continue

        # 跳过空行与纯水平分割线
        if not stripped or re.match(r"^-{3,}$", stripped):
            i += 1
            continue

        # 独立块级公式 $$...$$
        if stripped.startswith("$$"):
            eq_buf = []
            if stripped.endswith("$$") and len(stripped) > 4:
                eq_buf.append(stripped[2:-2])
                i += 1
            else:
                if len(stripped) > 2:
                    eq_buf.append(stripped[2:])
                i += 1
                while i < n and not lines[i].strip().endswith("$$"):
                    eq_buf.append(lines[i].strip())
                    i += 1
                if i < n:
                    last_l = lines[i].strip()[:-2]
                    if last_l:
                        eq_buf.append(last_l)
                    i += 1
            eq_str = clean_math_inner(" ".join(eq_buf))
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(6)
            _emit_sup_sub_runs(p, eq_str, font_size=10.5, is_bold=False, is_italic=True)
            continue

        # Markdown 表格块
        if stripped.startswith("|") and stripped.endswith("|"):
            tbl_lines = []
            while i < n and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            render_markdown_table(doc, tbl_lines)
            continue

        # 标题层级 (#, ##, ###)
        m_hdr = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m_hdr:
            lvl = len(m_hdr.group(1))
            htxt = m_hdr.group(2).strip()
            p = doc.add_paragraph()
            p.paragraph_format.keep_with_next = True
            if lvl == 1:
                p.paragraph_format.space_before = Pt(4)
                p.paragraph_format.space_after = Pt(10)
                append_formatted_runs(p, htxt, base_font_size=15.5, default_bold=True)
                for r in p.runs:
                    r.font.color.rgb = RGBColor(0x1B, 0x4F, 0x72)
            elif lvl == 2:
                p.paragraph_format.space_before = Pt(13)
                p.paragraph_format.space_after = Pt(5)
                append_formatted_runs(p, htxt, base_font_size=13.0, default_bold=True)
                for r in p.runs:
                    r.font.color.rgb = RGBColor(0x1B, 0x4F, 0x72)
            else:
                p.paragraph_format.space_before = Pt(9)
                p.paragraph_format.space_after = Pt(3)
                append_formatted_runs(p, htxt, base_font_size=11.5, default_bold=True)
                for r in p.runs:
                    r.font.color.rgb = RGBColor(0x22, 0x22, 0x22)
            i += 1
            continue

        # 引用块 (> ...)
        if stripped.startswith(">"):
            q_lines = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.32)
            p.paragraph_format.right_indent = Inches(0.20)
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(5)
            p.paragraph_format.line_spacing = 1.12
            append_formatted_runs(p, " ".join(q_lines), base_font_size=10.0, default_italic=True)
            continue

        # 若为英文主稿中的 Figure Legend 起始行 (- **Figure X: ...**)，自动在其正上方嵌入 600-DPI 高清大图！
        if embed_figures:
            for fig_key, png_path in FIGURE_PNG_MAP.items():
                if fig_key in stripped and stripped.startswith("- **Figure") and png_path.exists():
                    fp_img = doc.add_paragraph()
                    fp_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    fp_img.paragraph_format.space_before = Pt(12)
                    fp_img.paragraph_format.space_after = Pt(4)
                    fp_img.paragraph_format.keep_with_next = True
                    run_img = fp_img.add_run()
                    run_img.add_picture(str(png_path), width=Inches(6.65))
                    break

        # 无序列表或编号列表 (- ..., * ..., 1. ...)
        m_ul = re.match(r"^[-*]\s+(.*)$", stripped)
        m_ol = re.match(r"^(\d+\.)\s+(.*)$", stripped)
        if m_ul or m_ol:
            item_parts = [m_ul.group(1) if m_ul else f"{m_ol.group(1)} {m_ol.group(2)}"]
            is_bullet = bool(m_ul)
            i += 1
            # 吸收紧随其后的缩进续行（如 Figure legend 的第二行 (**A**) ...）
            while i < n and lines[i].startswith("  ") and not lines[i].strip().startswith(("-", "*", "|", "#")):
                cont = lines[i].strip()
                if not (cont.startswith("*(Files:") and "Figure" in cont):
                    item_parts.append(cont)
                i += 1
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.24)
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.15
            prefix = "• " if is_bullet else ""
            append_formatted_runs(p, prefix + " ".join(item_parts), base_font_size=10.5 if "Figure " in item_parts[0] else 10.8)
            continue

        # 普通正文段落
        para_buf = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if not nxt or nxt.startswith(("#", "|", "-", "*", ">", "$$")) or re.match(r"^\d+\.\s+", nxt):
                break
            para_buf.append(nxt)
            i += 1
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(5.5)
        p.paragraph_format.line_spacing = 1.15
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        append_formatted_runs(p, " ".join(para_buf), base_font_size=11.0)

    docx_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(docx_path))


# ==============================================================================
# 4. 导出后自动化格式与合规质检器
# ==============================================================================
def audit_docx_cleanliness(docx_path: Path) -> Dict:
    d = Document(str(docx_path))
    all_texts = [p.text for p in d.paragraphs]
    for t in d.tables:
        for row in t.rows:
            for cell in row.cells:
                all_texts.append(cell.text)
    blob = "\n".join(all_texts)
    return {
        "file": docx_path.name,
        "size_kb": round(docx_path.stat().st_size / 1024.0, 1),
        "n_paragraphs": len(d.paragraphs),
        "n_tables": len(d.tables),
        "n_inline_shapes_figures": len(d.inline_shapes),
        "residual_file_uri": blob.count("file:///"),
        "residual_latex_cmd": len(re.findall(r"\\(?:text|widehat|overline|mathbf|frac)\b", blob)),
        "residual_dollar": blob.count("$$"),
four independent US and European critical care repositoriesfour independent US and European critical care repositories blob)),
    }


def main() -> None:
    OUT_DOCX_DIR.mkdir(parents=True, exist_ok=True)

    jobs = [
        (
            MS_DIR / "00_Cover_Letter_LancetDigitalHealth_EN.md",
            OUT_DOCX_DIR / "00_Cover_Letter_LancetDigitalHealth.docx",
            "Cover Letter — CellGemma-E4B & Transatlantic Sepsis Target Trial Emulations",
            False,
        ),
        (
            MS_DIR / "01_Main_Manuscript_LancetDigitalHealth_EN.md",
            OUT_DOCX_DIR / "01_Main_Manuscript_LancetDigitalHealth.docx",
            "Virtual-Cell-Guided Host-Directed Drug Repurposing in Sepsis (OSF: osf.io/5vxft)",
            True,  # 自动嵌入 4 张 600-DPI 大图！
        ),
        (
            MS_DIR / "02_Supplementary_Appendix_EN.md",
            OUT_DOCX_DIR / "02_Supplementary_Appendix.docx",
            "Supplementary Appendix — Tables S1 to S6 (OSF: osf.io/5vxft)",
            False,
        ),
        (
            MS_DIR / "03_TARGET_and_TRIPOD_AI_Checklists.md",
            OUT_DOCX_DIR / "03_TARGET_and_TRIPOD_AI_Checklists.docx",
            "TARGET & TRIPOD+AI Reporting Checklists",
            False,
        ),
        (
            MS_DIR / "04_Peer_Review_Simulation_and_Point_by_Point_Response.md",
            OUT_DOCX_DIR / "04_Peer_Review_Rebuttal_Reference.docx",
            "Simulated Three-Domain Peer Review & Empirical Point-by-Point Rebuttal",
            False,
        ),
    ]

    print("================ 开始编译全套 Word (.docx) 顶刊投稿包 ================", flush=True)
    for src_md, dst_docx, hdr, emb in jobs:
        compile_markdown_to_docx(src_md, dst_docx, running_title=hdr, embed_figures=emb)
        audit = audit_docx_cleanliness(dst_docx)
        print(f"  [编译通过] {audit}", flush=True)
        assert audit["residual_file_uri"] == 0, f"发现残留 file:/// 链接: {dst_docx}"
        assert audit["residual_latex_cmd"] == 0, f"发现残留 LaTeX 命令: {dst_docx}"
        assert audit["residual_dollar"] == 0, f"发现残留 $$: {dst_docx}"
four independent US and European critical care repositories f"发现无关数据库字样: {dst_docx}"

    print(f"\n[全部 5 份投稿 .docx 编译并质检 100% 通过] 目录: {OUT_DOCX_DIR}", flush=True)


if __name__ == "__main__":
    main()
