"""Build report.docx from report.tex: same text, native Word equations, embedded Vazirmatn font.

Usage: python make_docx.py       (needs pandoc, python-docx, pypdf and LibreOffice for the page numbers)
"""
import copy
import os
import re
import subprocess
import sys
import tempfile
import uuid
import zipfile

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH as AL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt

os.chdir(os.path.dirname(os.path.abspath(__file__)))
NAVY, ORA, BLU, SOFT, MIST, LINE = "14304F", "E8692C", "2A7BDE", "5B6B7D", "F2F6FB", "C9D6E6"
FONT, FONT_FD = "Vazirmatn", "Vazirmatn FD"            # FD: Latin digits are drawn as Persian ones (page numbers etc.)
A, B, LRM, RLM = "\ue000", "\ue001", "\u200e", "\u200f"   # start / end of a left-to-right piece; direction marks
FA = lambda x: str(x).translate(str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹"))

# ------------------------------------------------------------------ 1. LaTeX -> pandoc-friendly LaTeX
t = open("report.tex", encoding="utf-8").read()
meta = {k: v for k, v in re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", t)}
cut = lambda s, tag: re.sub(rf"%BEGIN-{tag}.*?%END-{tag}", "", s, flags=re.S)
grab = lambda tag: re.search(rf"%BEGIN-{tag}(.*?)%END-{tag}", t, re.S)[1]
refs, english, cards = grab("REFS"), grab("EN"), grab("CARDS")
body = t[t.index(r"\begin{document}") + 16:t.index(r"\end{document}")]
body = cut(body, "TEXONLY")
body = re.sub(r"%BEGIN-CARDS.*?%END-CARDS", "CARDSHERE", body, flags=re.S)
body = re.sub(r"%BEGIN-REFS.*?%END-REFS", "\n\nREFSHERE\n\n", body, flags=re.S)
body = re.sub(r"%BEGIN-EN.*?%END-EN", "", body, flags=re.S)

cite = {k: i + 1 for i, k in enumerate(re.findall(r"\\bibitem\{(\w+)\}", refs))}
body = re.sub(r"\\cite\{([^}]*)\}", lambda m: "[" + "، ".join(FA(cite[k.strip()]) for k in m[1].split(",")) + "]", body)

# numbering of figures, tables, equations and sections
label, n = {}, dict(fig=0, tab=0, eq=0, sec=0, sub=0)
app = body.index(r"\appendix")
tok = r"\\section\{|\\subsection\{|\\begin\{figure\}|\\begin\{table\}|\\begin\{equation\}|\\caption\{|\\label\{([^}]*)\}"
cur, ins = "", []
for m in re.finditer(tok, body):
    s = m[0]
    if s.startswith(r"\section"):
        n["sec"] += 1; n["sub"] = 0
        if m.start() == body.index(r"\section{", app):
            n["sec"] = 101
        cur = {101: "آ", 102: "ب"}.get(n["sec"], FA(n["sec"])); ins.append((m.end(), cur + "\u2003"))
    elif s.startswith(r"\subsection"):
        n["sub"] += 1; cur = f"{FA(n['sec'])}{RLM}-{RLM}{FA(n['sub'])}"; ins.append((m.end(), cur + "\u2003"))
    elif s == r"\begin{figure}":
        kind = "fig"
    elif s == r"\begin{table}":
        kind = "tab"
    elif s == r"\begin{equation}":
        n["eq"] += 1; cur = FA(n["eq"])
    elif s == r"\caption{":
        n[kind] += 1; cur = FA(n[kind]); ins.append((m.end(), {"fig": "FIGCAP", "tab": "TABCAP"}[kind] + " "))
    else:
        label[m[1]] = cur
for p, s in reversed(ins):
    body = body[:p] + s + body[p:]
body = re.sub(r"\\ref\{([^}]*)\}", lambda m: label[m[1]], body)
body = re.sub(r"\\label\{[^}]*\}", "", body)

body = re.sub(r"\\begin\{keybox\}\{(.*)\}\n", lambda m: "\n\nBOXSTART \\\\textbf{%s}\n\n".replace("\\\\", "\\") % m[1], body).replace(r"\end{keybox}", "\n\nBOXEND\n\n")
cols = lambda c: "c" * len(re.findall("[prc]", re.sub(r"\{[^{}]*\}", "", c)))
body = re.sub(r"\\begin\{tabular\}\{(.*)\}\n", lambda m: "\\begin{tabular}{%s}\n" % cols(m[1]), body)
for a, b in ((r"\hrow", ""), (r"\zrow", ""), (r"\lastline", ""), (r"\small", ""), (r"\appendix", ""), (r"\vspace{4pt}", ""), (r"\vspace{10pt}", "")):
    body = body.replace(a, b)
body = re.sub(r"\\(addcontentsline|markboth)(\{[^{}]*\})+", "", body)
body = re.sub(r"\{figures/(\w+)\}", r"{figures/\1.png}", body)
body = body.replace(r"\emph{", r"\textbf{").replace(r"{}^{3}\mathrm{He}", r"\mathrm{³He}")
pre = (r"\newcommand{\hd}[1]{\textbf{#1}}\newcommand{\dev}[1]{#1}\newcommand{\lr}[1]{%s#1%s}\newcommand{\e}[2]{%s#1×۱۰\textsuperscript{#2}%s}" % (A, B, A, B))
tmp = tempfile.mkdtemp()
open(f"{tmp}/b.tex", "w", encoding="utf-8").write(pre + "\n\\begin{document}\n" + body + "\n\\end{document}\n")
subprocess.run(["pandoc", f"{tmp}/b.tex", "-f", "latex", "-o", f"{tmp}/b.docx", "--resource-path=."], check=True)

# ------------------------------------------------------------------ 2. styling helpers
D = docx.Document(f"{tmp}/b.docx")
W = lambda tag: qn("w:" + tag)


def el(tag, **kw):
    e = OxmlElement("w:" + tag)
    for k, v in kw.items():
        e.set(W(k), str(v))
    return e


def style_run(r, size=None, bold=None, color=None, rtl=True, sup=False, font=FONT):
    """Set font, size and direction in the order the schema requires."""
    pr = r._r.get_or_add_rPr()
    b = bold if bold is not None else pr.find(W("b")) is not None
    it = pr.find(W("i")) is not None
    sup = sup or (pr.find(W("vertAlign")) is not None)
    for c in list(pr):
        pr.remove(c)
    pr.append(el("rFonts", ascii=font, hAnsi=font, eastAsia=font, cs=font))
    if b:
        pr.append(el("b")); pr.append(el("bCs"))
    if it:
        pr.append(el("i")); pr.append(el("iCs"))
    if color:
        pr.append(el("color", val=color))
    if size:
        pr.append(el("sz", val=int(size * 2))); pr.append(el("szCs", val=int(size * 2)))
    if sup:
        pr.append(el("vertAlign", val="superscript"))
    if rtl:
        pr.append(el("rtl"))


PIECE = re.compile(r"[A-Za-z][A-Za-z0-9 ./()\-]*[A-Za-z0-9)]|[A-Za-z]")


def mark(x):
    """Add right-to-left marks next to Latin neighbours, never between a bracket and its content."""
    if not x.strip():
        return RLM + x
    a, b, c = re.fullmatch(r"([)\]،.:؛»!؟]*)(.*?)([(\[«]*)", x, re.S).groups()
    return a + RLM + b + RLM + c


def header_math(o):
    """(text, sub/superscript) pieces of a simple equation such as f_c^2/f_m."""
    res = []
    for x in o.iter(qn("m:t")):
        up = [a.tag.split("}")[1] for a in x.iterancestors()]
        res.append((x.text, "subscript" if "sub" in up else "superscript" if "sup" in up else None))
    return res


def split_runs(p, size=None, bold=None, color=None, ltr=False):
    """Cut every run into right-to-left and left-to-right pieces."""
    inside = False
    for r in list(p.iter(W("r"))):
        T = r.find(W("t"))
        if T is None or T.text is None:
            continue
        parts, s = [], T.text
        for piece in re.split(f"([{A}{B}])", s):
            if piece == A:
                inside = True; parts.append((LRM, True)); continue
            if piece == B:
                inside = False; parts.append((LRM, True)); continue
            if not piece:
                continue
            if inside or ltr:
                parts.append((piece, True)); continue
            k = 0
            for m in PIECE.finditer(piece):
                if m.start() > k:
                    parts.append((piece[k:m.start()], False))
                parts.append((m[0], True)); k = m.end()
            if k < len(piece):
                parts.append((piece[k:], False))
        # keep "PF1000, Poseidon" and "DPF78 41" in right-to-left order
        parts = [(x if l else mark(x), l) for x, l in parts]
        at = r
        for txt, l in parts:
            q = copy.deepcopy(r)
            q.find(W("t")).text = txt
            q.find(W("t")).set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
            link = r.getparent().tag == W("hyperlink") and r.getparent().get(W("anchor")) is None
            style_run(docx.text.run.Run(q, None), size, bold, BLU if link else color, rtl=not l)
            at.addnext(q); at = q
        r.getparent().remove(r)


def fmt(p, align=None, before=0, after=6, line=1.35, rtl=True, keep=False):
    pr = p.get_or_add_pPr() if hasattr(p, "get_or_add_pPr") else p._p.get_or_add_pPr()
    P = docx.text.paragraph.Paragraph(pr.getparent(), None)
    old = pr.find(W("bidi"))
    if old is not None:
        pr.remove(old)
    if rtl:
        pr._insert_bidi(el("bidi")) if hasattr(pr, "_insert_bidi") else pr.append(el("bidi"))
    f = P.paragraph_format
    f.space_before, f.space_after, f.line_spacing = Pt(before), Pt(after), line
    if keep:
        f.keep_with_next = True
    if align is not None:
        f.alignment = align
    order(pr)


ORD = "pStyle keepNext keepLines pageBreakBefore framePr widowControl numPr suppressLineNumbers pBdr shd tabs suppressAutoHyphens kinsoku wordWrap overflowPunct topLinePunct autoSpaceDE autoSpaceDN bidi adjustRightInd snapToGrid spacing ind contextualSpacing mirrorIndents suppressOverlap jc textDirection textAlignment textboxTightWrap outlineLvl divId cnfStyle rPr sectPr pPrChange".split()


def order(pr):
    k = sorted(list(pr), key=lambda c: ORD.index(c.tag.split("}")[1]) if c.tag.split("}")[1] in ORD else 99)
    for c in k:
        pr.remove(c)
    for c in k:
        pr.append(c)


def para(text="", size=11, bold=None, color="1D2733", align=AL.JUSTIFY, before=0, after=6, line=1.35, ltr=False, keep=False):
    p = D.add_paragraph()                               # created at the end, moved by the caller
    if text:
        p.add_run(text)
    fmt(p._p, align, before, after, line, rtl=not ltr, keep=keep)
    split_runs(p._p, size, bold, color, ltr)
    return p._p


def field(p, code, shown, size, color, bold=False, rtl=True):
    for kind in ("begin", "instr", "separate", "text", "end"):
        r = OxmlElement("w:r")
        if kind == "instr":
            i = el("instrText"); i.text = f" {code} "; i.set("{http://www.w3.org/XML/1998/namespace}space", "preserve"); r.append(i)
        elif kind == "text":
            x = el("t"); x.text = shown; r.append(x)
        else:
            r.append(el("fldChar", fldCharType=kind))
        style_run(docx.text.run.Run(r, None), size, bold, color, rtl, font=FONT_FD)
        p.append(r)


def borders(tcpr, **kw):
    b = el("tcBorders")
    for side in ("top", "left", "bottom", "right"):
        v = kw.get(side)
        b.append(el(side, val="single", sz=v[0], space=0, color=v[1]) if v else el(side, val="nil"))
    tcpr.append(b)


def table(rows, widths, cell_fmt, margins=(60, 110)):
    """rows: list of lists of lists of paragraph elements; right-to-left table with fixed widths (cm)."""
    tw = [int(w * 567) for w in widths]
    x = el("tbl"); pr = el("tblPr")
    pr.append(el("bidiVisual")); pr.append(el("tblW", w=sum(tw), type="dxa")); pr.append(el("jc", val="center")); pr.append(el("tblLayout", type="fixed"))
    m = el("tblCellMar")
    for s, v in (("top", margins[0]), ("left", margins[1]), ("bottom", margins[0]), ("right", margins[1])):
        m.append(el(s, w=v, type="dxa"))
    pr.append(m); x.append(pr)
    g = el("tblGrid")
    for w in tw:
        g.append(el("gridCol", w=w))
    x.append(g)
    for i, row in enumerate(rows):
        tr = el("tr"); trp = el("trPr"); trp.append(el("cantSplit"))
        if len(rows) > 1 and i == 0 and cell_fmt.__name__ == "data_cell":
            trp.append(el("tblHeader"))
        tr.append(trp); c = 0
        for ps, span in row:
            tc = el("tc"); tp = el("tcPr"); tp.append(el("tcW", w=sum(tw[c:c + span]), type="dxa"))
            if span > 1:
                tp.append(el("gridSpan", val=span))
            cell_fmt(tp, i, c, len(rows)); tp.append(el("vAlign", val="center")); tc.append(tp)
            for p in ps:
                tc.append(p)
            tr.append(tc); c += span
        x.append(tr)
    return x


def data_cell(tp, i, c, nr):
    borders(tp, bottom=(12, NAVY) if i == nr - 1 else None)
    if i == 0:
        tp.append(el("shd", val="clear", color="auto", fill=NAVY))
    elif i % 2 == 0:
        tp.append(el("shd", val="clear", color="auto", fill=MIST))


def box_cell(tp, i, c, nr):
    borders(tp, right=(30, ORA))
    tp.append(el("shd", val="clear", color="auto", fill=MIST))


def bare_cell(tp, i, c, nr):
    borders(tp)


def card_cell(tp, i, c, nr):
    col = ORA if i == 0 else BLU
    borders(tp, top=(24, col), left=(6, LINE), bottom=(6, LINE), right=(6, LINE))


# ------------------------------------------------------------------ 3. walk through the body
sec = D.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.4)
sec.top_margin, sec.bottom_margin, sec.header_distance, sec.footer_distance = Cm(2.7), Cm(2.4), Cm(1.3), Cm(1.1)
FULL = 16.2
B_ = D.element.body
ptext = lambda p: "".join(x.text or "" for x in p.iter(W("t")))
heads, eq, seq = [], 0, dict(fig=0, tab=0)


def heading(p, level, text):
    fmt(p, AL.START if hasattr(AL, "START") else AL.LEFT, {1: 22, 2: 14, 3: 10}[level], {1: 8, 2: 5, 3: 3}[level], 1.2, keep=True)
    split_runs(p, {1: 16, 2: 13, 3: 11.5}[level], True, {1: NAVY, 2: NAVY, 3: BLU}[level])
    pr = p.pPr
    pr.find(W("pStyle")).set(W("val"), f"Heading{level}")
    for tag in ("jc", "pBdr"):
        if pr.find(W(tag)) is not None:
            pr.remove(pr.find(W(tag)))
    pr.append(el("jc", val="start"))
    if level == 1:
        b = el("pBdr"); b.append(el("bottom", val="single", sz=8, space=4, color=LINE)); pr.append(b)
    order(pr)
    for x in p.findall(W("bookmarkStart")) + p.findall(W("bookmarkEnd")):
        p.remove(x)
    if level < 3:
        name = f"_Toc{1000 + len(heads)}"
        p.insert(1, el("bookmarkStart", id=1000 + len(heads), name=name)); p.append(el("bookmarkEnd", id=1000 + len(heads)))
        heads.append((level, text.replace(A, "").replace(B, ""), name))


def caption(p):
    s = ptext(p); kind = "fig" if "FIGCAP" in s else "tab"
    seq[kind] += 1
    for x in p.iter(W("t")):
        if x.text and ("FIGCAP" in x.text or "TABCAP" in x.text):
            x.text = re.sub(r"(FIG|TAB)CAP ?", "", x.text)
    if p.pPr is not None and p.pPr.find(W("pStyle")) is not None:
        p.pPr.find(W("pStyle")).set(W("val"), "Caption")
    fmt(p, AL.CENTER, 4 if kind == "fig" else 10, 12 if kind == "fig" else 5, 1.2, keep=kind == "tab")
    split_runs(p, 9.5, None, SOFT)
    rest = [c for c in p if c.tag != W("pPr")]
    for c in rest:
        p.remove(c)
    name = {"fig": "شکل", "tab": "جدول"}[kind]
    r = OxmlElement("w:r"); x = el("t"); x.text = name + " "; x.set("{http://www.w3.org/XML/1998/namespace}space", "preserve"); r.append(x)
    style_run(docx.text.run.Run(r, None), 9.5, True, NAVY); p.append(r)
    field(p, f"SEQ {name} \\* ARABIC", FA(seq[kind]), 9.5, NAVY, True)
    r = copy.deepcopy(r); r.find(W("t")).text = ": "; p.append(r)
    for c in rest:
        p.append(c)


def data_table(t_):
    rows, ncol = [], 0
    for tr in t_.iter(W("tr")):
        row = []
        for tc in tr.findall(W("tc")):
            gs = tc.find(W("tcPr") + "/" + W("gridSpan"))
            row.append(([p for p in tc.findall(W("p"))] or [OxmlElement("w:p")], int(gs.get(W("val"))) if gs is not None else 1))
        rows.append(row); ncol = max(ncol, sum(s for _, s in row))
    rows = [r for r in rows if any(ptext(p) or p.findall(".//" + qn("m:oMath")) for ps, _ in r for p in ps)]
    length = [0] * ncol
    for i, r in enumerate(rows):
        c = 0
        for ps, s in r:
            L = max(len(ptext(p)) + 5 * len(p.findall(".//" + qn("m:oMath"))) for p in ps)
            if s == 1:
                length[c] = max(length[c], L)
            c += s
    symbols = ncol == 4 and max(length) < 45 and length[0] < 20 and length[2] < 20 and length[1] > 20
    wide = max(length) > 45
    if wide and ncol == 2:
        w = [6.2, 10.0]
    elif symbols:
        w = [2.5, 5.6, 2.5, 5.6]
    else:
        w = [max(2.1, 0.205 * x + 0.5) for x in length]
        k = min(1.0, FULL / sum(w)); w = [x * k for x in w]
    for i, r in enumerate(rows):
        c = 0
        for ps, s in r:
            for p in ps:
                left = (c == 0 and not symbols) or (symbols and c % 2 == 1) or (wide and ncol == 2)
                pr = p.get_or_add_pPr()
                for x in list(pr):
                    pr.remove(x)
                fmt(p, AL.CENTER, 1, 1, 1.15, keep=i < len(rows) - 1)
                if left:
                    p.pPr.find(W("jc")).set(W("val"), "start")
                split_runs(p, 9.5, True if i == 0 else None, "FFFFFF" if i == 0 else "1D2733")
                if i == 0:                                    # symbols in the dark header: white text instead of an equation
                    for o in p.findall(".//" + qn("m:oMath")):
                        at = o
                        for x, sub in header_math(o):
                            r = OxmlElement("w:r"); t = el("t"); t.text = x; r.append(t)
                            style_run(docx.text.run.Run(r, None), 10.5, True, "FFFFFF", rtl=False)
                            if sub:
                                r.rPr.append(el("vertAlign", val=sub)); order(r.rPr)
                            at.addnext(r); at = r
                        o.getparent().remove(o)
            c += s
    return table(rows, w, data_cell)


out, box, nfig = [], None, 0
for e in list(B_):
    tag = e.tag.split("}")[1]
    if tag == "sectPr":
        continue
    B_.remove(e)
    put = (box if box is not None else out).append
    if tag == "tbl":
        # pandoc >= 3 may wrap a figure in a one-cell table
        if e.findall(".//" + qn("w:drawing")):
            for p in e.iter(W("p")):
                out.append(copy.deepcopy(p))
            continue
        put(data_table(e)); put(para("", 4, after=4, line=1.0)); continue
    if tag != "p":
        continue
    s, st = ptext(e), (e.pPr.find(W("pStyle")).get(W("val")) if e.pPr is not None and e.pPr.find(W("pStyle")) is not None else "")
    if st.startswith("Heading"):
        heading(e, int(st[-1]), s); out.append(e)
    elif "BOXSTART" in s:
        for x in e.iter(W("t")):
            x.text = (x.text or "").replace("BOXSTART ", "").replace("BOXSTART", "")
        fmt(e, None, 2, 3, 1.25); split_runs(e, 11.5, True, NAVY); e.pPr.append(el("jc", val="start")); order(e.pPr)
        box = [e]
    elif "BOXEND" in s:
        out.append(table([[(box, 1)]], [FULL], box_cell, (120, 220))); out.append(para("", 4, after=4, line=1.0)); box = None
    elif "CARDSHERE" in s:
        out.append("CARDS")
    elif "REFSHERE" in s:
        out.append("REFS")
    elif "FIGCAP" in s or "TABCAP" in s:
        caption(e); put(e)
    elif e.findall(".//" + qn("w:drawing")):
        for x in e.iter(qn("wp:extent"), qn("a:ext")):
            if x.get("cx"):
                cx, cy = int(x.get("cx")), int(x.get("cy")); w = int(Cm(13.4 if nfig < 2 else FULL if cx / cy > 1.35 else 15.5)); x.set("cx", str(w)); x.set("cy", str(int(cy * w / cx)))
        nfig += 1
        for x in list(e.pPr) if e.pPr is not None else []:
            e.pPr.remove(x)
        fmt(e, AL.CENTER, 8, 2, 1.0, rtl=False, keep=True); put(e)
    elif e.findall(".//" + qn("m:oMathPara")):
        eq += 1
        op = e.find(".//" + qn("m:oMathPara")); kids = list(e); i = kids.index(op)
        head = [k for k in kids[:i] if k.tag != W("pPr")]; tail = kids[i + 1:]
        def side(ks):
            if any(ptext(k).strip() or k.tag.startswith("{http://schemas.openxmlformats.org/officeDocument/2006/math}") for k in ks):
                q = OxmlElement("w:p")
                for k in ks:
                    q.append(k)
                fmt(q, AL.JUSTIFY); split_runs(q, 11, None, "1D2733"); put(q)
        side(head)
        num = para(f"({FA(eq)})", 11, align=AL.CENTER, after=0, line=1.0)
        q = OxmlElement("w:p"); fmt(q, AL.CENTER, 0, 0, 1.0, rtl=False); q.append(op)
        put(table([[([num], 1), ([q], 1), ([para("", 11, after=0, line=1.0)], 1)]], [1.4, FULL - 2.8, 1.4], bare_cell, (70, 20)))
        put(para("", 3, after=2, line=1.0))
        side(tail)
    else:
        num = e.pPr is not None and e.pPr.find(W("numPr")) is not None
        if not s.strip() and not e.findall(".//" + qn("m:oMath")):
            continue
        fmt(e, AL.CENTER if "github.com" in s and len(s) < 60 else AL.JUSTIFY, 0, 4 if num else 7, 1.35)
        split_runs(e, 11, None, "1D2733"); put(e)

# a figure straight after a heading goes below the first paragraph, so that the heading never drags half a page of white space
isfig = lambda x: not isinstance(x, str) and bool(x.findall(".//" + qn("w:drawing")))
ishead = lambda x: not isinstance(x, str) and x.tag == W("p") and x.pPr is not None and x.pPr.find(W("pStyle")) is not None and x.pPr.find(W("pStyle")).get(W("val")).startswith("Heading")
i = 1
while i < len(out) - 2:
    q = out[i + 2]
    if isfig(out[i]) and ishead(out[i - 1]) and not isinstance(q, str) and q.tag == W("p") and not isfig(q) and not ishead(q) and len(ptext(q)) > 80:
        j = i + 3
        if ptext(q).strip().endswith(":"):                   # keep the announced equation or list with its paragraph
            while not isinstance(out[j], str) and (out[j].tag == W("tbl") or not ptext(out[j]).strip() or out[j].find(W("pPr") + "/" + W("numPr")) is not None):
                j += 1
        out[i:j] = out[i + 2:j] + out[i:i + 2]
        i = j - 1
    i += 1

# numbered / bulleted lists: right-to-left indents, orange bullets, Persian numbers
num_part = D.part.numbering_part.element
for lvl in num_part.iter(W("lvl")):
    i = int(lvl.get(W("ilvl"))); pr = lvl.find(W("pPr"))
    if pr is not None:
        lvl.remove(pr)
    pr = el("pPr"); pr.append(el("ind", start=420 * (i + 1), hanging=340)); 
    old = lvl.find(W("rPr"))
    if old is not None:
        lvl.remove(old)
    bullet = lvl.find(W("numFmt")).get(W("val")) == "bullet"
    rp = el("rPr")
    if bullet:
        lvl.find(W("lvlText")).set(W("val"), "•")
    else:
        lvl.find(W("numFmt")).set(W("val"), "decimal")
    rp.append(el("rFonts", ascii=FONT_FD, hAnsi=FONT_FD, cs=FONT_FD)); rp.append(el("b")); rp.append(el("bCs")); rp.append(el("color", val=ORA)); rp.append(el("sz", val=22)); rp.append(el("szCs", val=22)); rp.append(el("rtl"))
    lvl.append(pr); lvl.append(rp)

# ------------------------------------------------------------------ 4. cards, references, English abstract
plain = lambda s: re.sub(r"[{}]", "", re.sub(r"\\(?:dev|lr|textbf|color|small|centering|cardnum)\b", "", s)).replace("\\\\", " ").replace("  ", " ").strip()
C = [(k, a, plain(b)) for k, a, b in re.findall(r"\\cardnum\{(\w+)\}\{(.*?)\}\\small (.*?)\\end\{persian\}", cards, re.S)]
C = [C[1], C[0], C[3], C[2]]                           # first cell is on the right


def card(c):
    col = {"ora": ORA, "blu": BLU}[c[0]]
    return ([para(c[1], 18, True, col, AL.CENTER, 6, 2, 1.1), para(c[2], 9.5, None, "1D2733", AL.CENTER, 0, 6, 1.2)], 1)


cards_t = table([[card(C[0]), card(C[1])], [card(C[2]), card(C[3])]], [8.1, 8.1], card_cell, (60, 120))


def latin(s):
    """Small LaTeX-to-runs converter for the English parts."""
    p = OxmlElement("w:p")
    s = s.replace("``", "“").replace("''", "”").replace("--", "–").replace(r"\%", "%").replace("~", "\u00a0").replace("\n", " ")
    s = re.sub(r"\\cite\{(\w+)\}", lambda m: f"[{cite[m[1]]}]", s)
    for m in re.finditer(r"\\emph\{(.*?)\}|\\textbf\{(.*?)\}|\\href\{(.*?)\}\{(.*?)\}|([^\\]+)", s):
        txt = m[1] or m[2] or m[4] or m[5]
        r = OxmlElement("w:r"); x = el("t"); x.text = txt; x.set("{http://www.w3.org/XML/1998/namespace}space", "preserve"); r.append(x)
        R = docx.text.run.Run(r, None)
        if m[1]:
            r.insert(0, el("rPr")); r[0].append(el("i"))
        style_run(R, 9.5, bool(m[2]), BLU if m[3] else "1D2733", rtl=False)
        if m[3]:
            h = OxmlElement("w:hyperlink"); h.set(qn("r:id"), D.part.relate_to(m[3], "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)); h.append(r); p.append(h)
        else:
            p.append(r)
    return p


ref_ps = []
h = para("مراجع"); h.pPr.insert(0, el("pStyle", val="Heading1")); heading(h, 1, "مراجع"); h.pPr.append(el("pageBreakBefore")); order(h.pPr); ref_ps.append(h)
for i, x in enumerate(re.findall(r"\\bibitem\{\w+\} (.*)", refs), 1):
    p = latin(f"[{i}]\t" + x); fmt(p, AL.LEFT, 0, 4, 1.2, rtl=False)
    ind = el("ind", left=520, hanging=520); tabs = el("tabs"); tabs.append(el("tab", val="left", pos=520)); p.pPr.append(ind); p.pPr.append(tabs); order(p.pPr)
    for T in p.iter(W("t")):                             # a real tab after the number
        if T.text and "\t" in T.text:
            a, b = T.text.split("\t"); r = T.getparent(); T.text = a; r.append(el("tab")); y = el("t"); y.text = b; y.set("{http://www.w3.org/XML/1998/namespace}space", "preserve"); r.append(y)
            break
    ref_ps.append(p)

en = [para("Abstract", ltr=True)]
en[0].pPr.insert(0, el("pStyle", val="Heading1")); en[0].pPr.append(el("pageBreakBefore"))
title_en = re.search(r"\\color\{navy\} (.*?)\\par", english)[1]
main_en = re.search(r"\\vspace\{4pt\}\n(.*?)\n\n", english, re.S)[1]
kw_en = re.search(r"\\textbf\{Keywords:\} (.*)", english)[1]
heading(en[0], 1, "چکیده‌ی انگلیسی (Abstract)")
b_ = en[0].pPr.find(W("bidi")); en[0].pPr.remove(b_)
for r in en[0].iter(W("rtl")):
    r.getparent().remove(r)
en.append(para(title_en, 12.5, True, NAVY, AL.LEFT, 4, 8, 1.2, ltr=True))
for s in (main_en, r"\textbf{Keywords:} " + kw_en):
    p = latin(s); fmt(p, AL.JUSTIFY, 0, 8, 1.35, rtl=False)
    for z in list(p.iter(W("sz"))) + list(p.iter(W("szCs"))):
        z.set(W("val"), "22")
    en.append(p)

# ------------------------------------------------------------------ 5. cover and contents
def cover_cell(tp, i, c, nr):
    borders(tp, bottom=(36, ORA)); tp.append(el("shd", val="clear", color="auto", fill=NAVY))


clean = lambda s: re.sub(r"\\lr\{(.*?)\}", r"\1", s).replace("~", "\u00a0")
panel = [para(meta["university"], 14, True, "FFFFFF", AL.CENTER, 26, 0, 1.2), para(meta["department"], 11, None, "D5DCE5", AL.CENTER, 2, 60, 1.2),
         para(clean(meta["reporttitle"]), 24, True, "FFFFFF", AL.CENTER, 0, 14, 1.3), para(clean(meta["reportsubtitle"]), 13, None, "D5DCE5", AL.CENTER, 0, 80, 1.3)]
info = [("نگارش", "studentname"), ("شماره‌ی دانشجویی", "studentid"), ("استاد راهنما", "supervisor"), ("تاریخ", "reportdate")]
cover = [table([[(panel, 1)]], [FULL], cover_cell, (200, 400)), para(clean(meta["coursename"]), 12, None, SOFT, AL.CENTER, 50, 26, 1.2),
         table([[([para(a, 11, None, SOFT, AL.LEFT, 4, 4, 1.2)], 1), ([para(meta[b], 11.5, True, NAVY, AL.LEFT, 4, 4, 1.2)], 1)] for a, b in info], [4.2, 6.4], bare_cell),
         para("", 2, after=0, line=1.0)]
for p in cover[2].iter(W("p")):
    p.pPr.find(W("jc")).set(W("val"), "start")


def contents(pages):
    ps = [para("فهرست مطالب", 16, True, NAVY, AL.LEFT, 0, 10, 1.2)]
    ps[0].pPr.find(W("jc")).set(W("val"), "start"); ps[0].pPr.append(el("pageBreakBefore"))
    b = el("pBdr"); b.append(el("bottom", val="single", sz=8, space=4, color=LINE)); ps[0].pPr.append(b); order(ps[0].pPr)
    for i, (lev, txt, name) in enumerate(heads):
        p = OxmlElement("w:p"); fmt(p, None, 5 if lev == 1 else 0, 1, 1.05)
        p.pPr.insert(0, el("pStyle", val=f"TOC{lev}"))
        tabs = el("tabs"); tabs.append(el("tab", val="end", leader="dot", pos=int(FULL * 567))); p.pPr.append(tabs)
        if lev == 2:
            p.pPr.append(el("ind", start=400))
        order(p.pPr)
        if i == 0:
            for kind in ("begin", "i", "separate"):
                r = OxmlElement("w:r")
                if kind == "i":
                    x = el("instrText"); x.text = ' TOC \\o "1-2" \\h \\z \\u '; x.set("{http://www.w3.org/XML/1998/namespace}space", "preserve"); r.append(x)
                else:
                    r.append(el("fldChar", fldCharType=kind))
                p.append(r)
        h_ = el("hyperlink", anchor=name, history=1)
        r = OxmlElement("w:r"); x = el("t"); x.text = txt; r.append(x); h_.append(r); p.append(h_)
        split_runs(p, 11 if lev == 1 else 10.5, lev == 1, NAVY if lev == 1 else "1D2733")
        r = OxmlElement("w:r"); r.append(el("tab")); style_run(docx.text.run.Run(r, None), 10, False, SOFT); h_.append(r)
        field(h_, f"PAGEREF {name} \\h", FA(pages.get(i, "")), 10.5, NAVY, lev == 1)
        if i == len(heads) - 1:
            r = OxmlElement("w:r"); r.append(el("fldChar", fldCharType="end")); p.append(r)
        ps.append(p)
    return ps


seqs = []
for x in out:
    seqs += [cards_t, para("", 4, after=4, line=1.0)] if isinstance(x, str) and x == "CARDS" else ref_ps if isinstance(x, str) else [x]
seqs += en
# order of headings in the contents must follow the document
pos = {x.get(W("name")): i for i, p in enumerate(seqs) for x in p.iter(W("bookmarkStart"))}
heads.sort(key=lambda h: pos[h[2]])
first = next(i for i, x in enumerate(seqs) if x.tag == W("p") and "مقدمه" in ptext(x) and x.pPr.find(W("pStyle")) is not None)
abstract = seqs[0]; abstract.pPr.append(el("pageBreakBefore")); order(abstract.pPr)
seqs[first].pPr.append(el("pageBreakBefore")); order(seqs[first].pPr)

for p in list(B_):
    if p.tag != W("sectPr"):
        B_.remove(p)
sect = B_.find(W("sectPr"))
MARK = OxmlElement("w:p")
for x in cover + seqs[:first] + [MARK] + seqs[first:]:
    sect.addprevious(x)

# ------------------------------------------------------------------ 6. styles, header, footer, settings
for name, size, col in (("Normal", 11, "1D2733"), ("Heading 1", 16, NAVY), ("Heading 2", 13, NAVY), ("Heading 3", 11.5, BLU), ("Caption", 9.5, SOFT)):
    try:
        st = D.styles[name]
    except KeyError:
        continue
    pr = st.element.get_or_add_rPr()
    for c in list(pr):
        pr.remove(c)
    pr.append(el("rFonts", ascii=FONT, hAnsi=FONT, eastAsia=FONT, cs=FONT))
    if name.startswith("Heading"):
        pr.append(el("b")); pr.append(el("bCs"))
    pr.append(el("color", val=col)); pr.append(el("sz", val=int(size * 2))); pr.append(el("szCs", val=int(size * 2)))
    pr.append(el("lang", val="en-US", bidi="fa-IR"))
for lev in (1, 2):
    if f"TOC{lev}" not in [s.style_id for s in D.styles]:
        D.styles.element.append(parse_xml(f'<w:style {nsdecls("w")} w:type="paragraph" w:styleId="TOC{lev}"><w:name w:val="toc {lev}"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:uiPriority w:val="39"/><w:unhideWhenUsed/><w:pPr><w:bidi/></w:pPr></w:style>'))
for sid in ("Footer", "Header"):
    if sid not in [x.style_id for x in D.styles]:
        D.styles.element.append(parse_xml(f'<w:style {nsdecls("w")} w:type="paragraph" w:styleId="{sid}"><w:name w:val="{sid.lower()}"/><w:basedOn w:val="Normal"/><w:uiPriority w:val="99"/><w:pPr><w:bidi/></w:pPr>'
                                          f'<w:rPr><w:rFonts w:ascii="{FONT_FD}" w:hAnsi="{FONT_FD}" w:cs="{FONT_FD}"/><w:b/><w:bCs/><w:color w:val="{NAVY}"/><w:sz w:val="20"/><w:szCs w:val="20"/></w:rPr></w:style>'))
sec.different_first_page_header_footer = True
hp = sec.header.paragraphs[0]; hp.add_run(clean(meta.get("headtext", "")) or "کالیبراسیون بیزی مدل Lee")
fmt(hp._p, None, 0, 0, 1.0); split_runs(hp._p, 9, None, SOFT)
b = el("pBdr"); b.append(el("bottom", val="single", sz=6, space=5, color=LINE)); hp._p.pPr.append(b); order(hp._p.pPr)
fp = sec.footer.paragraphs[0]; fmt(fp._p, AL.CENTER, 0, 0, 1.0); field(fp._p, "PAGE", "۱", 10, NAVY, True)
g = sect.find(W("pgNumType"))
if g is None:
    g = el("pgNumType"); sect.append(g)
g.set(W("start"), "0")
sect.find(W("pgMar")).set(W("gutter"), "0")
KS = "headerReference footerReference footnotePr endnotePr type pgSz pgMar paperSrc pgBorders lnNumType pgNumType cols formProt vAlign noEndnote titlePg textDirection bidi rtlGutter docGrid".split()
sect.append(el("bidi"))
k = sorted(list(sect), key=lambda c: KS.index(c.tag.split("}")[1]) if c.tag.split("}")[1] in KS else 99)
for c in k:
    sect.remove(c)
for c in k:
    sect.append(c)
for x in num_part.iter(W("nsid"), W("tmpl")):
    x.set(W("val"), x.get(W("val")).rjust(8, "0")[-8:])
DPR = ["begChr", "sepChr", "endChr", "grow", "shp", "ctrlPr"]
for x in [y for p in seqs for y in p.iter(qn("m:dPr"))]:
    k = sorted(list(x), key=lambda c: DPR.index(c.tag.split("}")[1]))
    for c in k:
        x.remove(c); x.append(c)
SO = "name aliases basedOn next link autoRedefine hidden uiPriority semiHidden unhideWhenUsed qFormat locked personal personalCompose personalReply rsid pPr rPr tblPr trPr tcPr tblStylePr".split()
for st in D.styles.element.iter(W("style")):
    if st.find(W("pPr")) is not None:
        order(st.find(W("pPr")))
    k = sorted(list(st), key=lambda c: SO.index(c.tag.split("}")[1]))
    for c in k:
        st.remove(c); st.append(c)
        c.tail = None
    for y in st.iter():
        if not (y.text or "").strip() or y.tag != W("t"):
            y.text = y.tail = None
    for tp in st.iter(W("tcPr")):
        k = sorted(list(tp), key=lambda c: ["tcW", "tcBorders", "shd", "noWrap", "tcMar", "textDirection", "tcFitText", "vAlign", "hideMark"].index(c.tag.split("}")[1]))
        for c in k:
            tp.remove(c); tp.append(c)
cp = D.core_properties
cp.title, cp.author, cp.language, cp.comments, cp.keywords = meta["reporttitle"].replace("~", " "), meta["studentname"], "fa-IR", "", ""


def finish(pages, name):
    toc = contents(pages)
    for x in toc:
        MARK.addprevious(x)
    raw = f"{tmp}/raw.docx"; D.save(raw)
    for x in toc:
        B_.remove(x)
    embed(raw, name)


def embed(src, dst):
    """Embed the Vazirmatn font (obfuscated as ECMA-376 part 4 requires), so any Word shows it."""
    z = zipfile.ZipFile(src); files = {n: z.read(n) for n in z.namelist() if not n.endswith("/")}
    x = rel = ""
    faces = [(FONT, "embedRegular", "Vazirmatn-Regular"), (FONT, "embedBold", "Vazirmatn-Bold"),
             (FONT_FD, "embedRegular", "Vazirmatn-FD-Regular"), (FONT_FD, "embedBold", "Vazirmatn-FD-Bold")]
    for i, (fam, tag, f) in enumerate(faces, 1):
        guid = str(uuid.uuid5(uuid.NAMESPACE_URL, f)).upper(); key = bytes.fromhex(guid.replace("-", ""))[::-1]
        d = bytearray(open(f"fonts/{f}.ttf", "rb").read())
        for j in range(32):
            d[j] ^= key[j % 16]
        files[f"word/fonts/font{i}.odttf"] = bytes(d)
        if tag == "embedRegular":
            x += f'<w:font w:name="{fam}"><w:charset w:val="00"/><w:family w:val="auto"/><w:pitch w:val="variable"/>'
        x += f'<w:{tag} r:id="rId{i}" w:fontKey="{{{guid}}}"/>' + ("</w:font>" if tag == "embedBold" else "")
        rel += f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/font" Target="fonts/font{i}.odttf"/>'
    files["word/fontTable.xml"] = f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:fonts {nsdecls("w", "r")}>{x}</w:fonts>'.encode()
    files["word/_rels/fontTable.xml.rels"] = f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{rel}</Relationships>'.encode()
    ct = files["[Content_Types].xml"].decode()
    if "odttf" not in ct:
        ct = re.sub(r"(<Types[^>]*>)", r'\1<Default Extension="odttf" ContentType="application/vnd.openxmlformats-officedocument.obfuscatedFont"/>', ct)
    if "fontTable.xml" not in ct:
        ct = ct.replace("</Types>", '<Override PartName="/word/fontTable.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.fontTable+xml"/></Types>')
    files["[Content_Types].xml"] = ct.encode()
    dr = files["word/_rels/document.xml.rels"].decode()
    if "fontTable" not in dr:
        dr = dr.replace("</Relationships>", '<Relationship Id="rIdFT" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/fontTable" Target="fontTable.xml"/></Relationships>')
        files["word/_rels/document.xml.rels"] = dr.encode()
    files["word/settings.xml"] = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:settings {nsdecls("w", "m")}><w:zoom w:percent="100"/><w:embedTrueTypeFonts/><w:defaultTabStop w:val="720"/><w:characterSpacingControl w:val="doNotCompress"/><w:compat><w:compatSetting w:name="compatibilityMode" w:uri="http://schemas.microsoft.com/office/word" w:val="15"/></w:compat><m:mathPr><m:mathFont m:val="Cambria Math"/><m:brkBin m:val="before"/><m:brkBinSub m:val="--"/><m:smallFrac m:val="0"/><m:dispDef/><m:lMargin m:val="0"/><m:rMargin m:val="0"/><m:defJc m:val="centerGroup"/><m:wrapIndent m:val="1440"/><m:intLim m:val="subSup"/><m:naryLim m:val="undOvr"/></m:mathPr><w:themeFontLang w:val="en-US" w:bidi="fa-IR"/><w:decimalSymbol w:val="."/><w:listSeparator w:val=","/></w:settings>'''.encode()
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as o:
        for n_ in ["[Content_Types].xml"] + [k for k in files if k != "[Content_Types].xml"]:
            o.writestr(n_, files[n_])


def pdf(name):
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", tmp, name], check=True, capture_output=True)
    import pypdf
    R_ = pypdf.PdfReader(f"{tmp}/{os.path.basename(name)[:-5]}.pdf"); L = []

    def walk(o):
        for y in o:
            walk(y) if isinstance(y, list) else L.append(R_.get_destination_page_number(y))
    walk(R_.outline)
    return L


# first pass finds the pages of the headings, second pass writes them into the contents
finish({}, "report.docx")
levels3 = [x.pPr.find(W("pStyle")).get(W("val")) for x in seqs if x.tag == W("p") and x.pPr is not None and x.pPr.find(W("pStyle")) is not None and x.pPr.find(W("pStyle")).get(W("val")).startswith("Heading")]
P_ = pdf("report.docx")
if len(P_) != len(levels3):
    sys.exit(f"outline has {len(P_)} entries, document has {len(levels3)} headings")
P_ = [p for p, l in zip(P_, levels3) if l != "Heading3"]
finish(dict(enumerate(P_)), "report.docx")
print("report.docx:", len(heads), "headings,", seq, "equations", eq)
