"""Persian labels and print-size layout for the figures of the report (used by figures.py fa)."""
import glob
import os
import re

import matplotlib.font_manager as fm
from matplotlib.patheffects import withStroke
from matplotlib.text import Text

DEV = "(PF1000|Poseidon|DPF78)"
M = "\u200e"                             # left-to-right mark: keeps "9 µs" or "16 cm" in order
RULES = [
    (r"short window", "بازه‌ی کوتاه"), (r"long window", "بازه‌ی بلند"),
    (r"Measured pinch current ±20%", "جریان پینچ اندازه‌گیری‌شده " + M + "±20%"),
    (r"Measured current \(own scale\)", "جریان اندازه‌گیری‌شده (مقیاس جدا)"),
    (r"Measured", "اندازه‌گیری"), (r"measured", "اندازه‌گیری"), (r" this shot", " این شلیک"),
    (r"Published manual fit", "برازش دستی منتشرشده"),
    (r"Axial", "محوری"), (r"Radial", "شعاعی"), (r"Pinch", "پینچ"), (r"Expanded column", "ستون منبسط‌شده"), (r"Lee model", "مدل Lee"),
    (r"Time \(µs\)", "زمان " + "(µs)"), (r"Total current \(MA\)", "جریان کل " + "(MA)"),
    (r"Current \(kA\)", "جریان " + "(kA)"), (r"Pinch current \(kA\)", "جریان پینچ " + "(kA)"),
    (r"Total current", "جریان کل"), (r"Plasma current \(magnetic probe\)", "جریان پلاسما (پروب مغناطیسی)"),
    (DEV + r", (\d+ kV), ([\d.]+ Torr) D₂", lambda m: m[1] + "\n" + m[2] + ", " + m[3] + " D₂"),
    (r"Axial mass factor fm", "ضریب جرم محوری " + "(fm)"), (r"Axial current factor fc", "ضریب جریان محوری " + "(fc)"),
    (r"Radial mass factor fmr", "ضریب جرم شعاعی " + "(fmr)"), (r"Radial current factor fcr", "ضریب جریان شعاعی " + "(fcr)"),
    (DEV + ": axial phase", lambda m: "فاز محوری " + m[1]), (DEV + ": radial phase", lambda m: "فاز شعاعی " + m[1]),
    (DEV + ": pressure", lambda m: "فشار، " + m[1]), (DEV + ": anode radius", lambda m: "شعاع آند، " + m[1]),
    (DEV + ": synthetic-data check", lambda m: m[1]), (DEV + " measurements", lambda m: "اندازه‌گیری‌های " + m[1]),
    (r"Before the plateau: (.*)", lambda m: "بازه‌ی کوتاه، " + tr(m[1])), (r"With the plateau: (.*)", lambda m: "بازه‌ی بلند، " + tr(m[1])),
    (r"published equations", "معادلات منتشرشده"), (r"Published equations", "معادلات منتشرشده"),
    (r"original-code conventions", "قرارداد برنامه‌ی اصلی"), (r"Original-code conventions", "قرارداد برنامه‌ی اصلی"),
    (r"literature prior", "پیش‌فرض ادبیات"),
    (r"Computed neutron yield( per shot)?", "بهره‌ی نوترون محاسبه‌شده"), (r"Median yield / its maximum", "بهره‌ی میانه به بیشینه‌ی آن"),
    (r"D₂ pressure \(Torr\)", "فشار دوتریوم " + "(Torr)"),
    (r"Anode radius \(cm\), cathode fixed at ([\d.]+) cm", lambda m: "شعاع آند " + "(cm)" + "؛ کاتد " + M + m[1] + " cm"),
    (r"Predicted from the total current alone", "پیش‌بینی فقط از جریان کل"),
    (r"±2 s.e. for (\d+) data sets", lambda m: "خطای آماری " + m[1] + " داده " + M + "(±2 s.e.)"),
    (r"Neutron yield", "بهره‌ی نوترون"), (r"Four factors \(mean\)", "میانگین چهار ضریب"),
    (r"Nominal credible level", "سطح اطمینان اسمی"), (r"Fraction containing the truth", "سهم موارد شامل جواب درست"),
    (r"Factor by which Cn must be multiplied\nto match the measured yield", "ضریب لازم برای " + "Cn"),
    (r"(PF1000|Poseidon)( shot (\d+))?, (short|long) fit", lambda m: ("کوتاه" if m[4] == "short" else "بلند") + ("، شلیک " + m[3] if m[2] else "") + "، " + m[1]),
    (r"Started at the high-current solution", "شروع از جواب پرجریان"), (r"Started at the low-current solution", "شروع از جواب کم‌جریان"),
    (r"End of the fitted interval \(µs\)", "پایان بازه‌ی برازش " + "(µs)"),
    (r"Baseline", "حالت پایه"), (r"Other random seed", "بذر تصادفی دیگر"), (r"Factor limits widened", "حدود ضرایب بازتر"),
    (r"Circuit priors twice as wide", "عدم قطعیت مدار ×2"), (r"Circuit priors half as wide", "عدم قطعیت مدار ÷2"), (r"Circuit exactly known", "مدار کاملاً معلوم"),
    (r"Expected misfit ×3", "خطای مدل ×3"), (r"Expected misfit ÷3", "خطای مدل ÷3"), (r"Correlation time ×3", "زمان همبستگی ×3"), (r"Correlation time ÷3", "زمان همبستگی ÷3"),
]
FARSI = re.compile("[\u0600-\u06ff]")
KEEP = re.compile(DEV + r"|[\d.,×⁰¹²³⁴⁵⁶⁷⁸⁹\-−+ ]*|\$.*\$")


def tr(s):
    if FARSI.search(s):
        return s
    for pat, rep in RULES:
        m = re.fullmatch(pat, s)
        if m:
            return rep(m) if callable(rep) else rep
    if not KEEP.fullmatch(s):
        raise ValueError(f"no Persian translation for {s!r}")
    return s


def setup(plt):
    for p in glob.glob("report/fonts/*.ttf"):
        fm.fontManager.addfont(p)
    plt.rcParams.update({"font.family": ["Vazirmatn", "DejaVu Sans"], "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "center",
                         "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "mathtext.fontset": "custom",
                         "mathtext.rm": "Vazirmatn", "mathtext.it": "STIXGeneral:italic", "pdf.fonttype": 42, "lines.linewidth": 1.7})
    make = plt.subplots
    plt.subplots = lambda *a, figsize=(6, 4), **k: make(*a, figsize=(figsize[0] * .575, figsize[1] * .655), **k)


def save(f, name):
    f.canvas.draw()                       # creates the tick labels
    for ax in f.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lab = [t.get_text() for t in axis.get_ticklabels()]
            if any(re.search("[A-Za-z]{3}", x) and not x.startswith("$") for x in lab):
                axis.set_ticks(axis.get_ticklocs(), [tr(x) for x in lab])
    for t in f.findobj(Text):
        if t.get_text() and not re.search("[\u0600-\u06ff]", t.get_text()) and re.search("[A-Za-z]", t.get_text()):
            t.set_text(tr(t.get_text()))
    for ax in f.axes:
        for t in ax.texts:                # keep value labels readable where they cross a line
            t.set_path_effects([withStroke(linewidth=2, foreground="white", alpha=.8)])
    # legends go below the axes: one for the whole figure if all panels share it
    old = [(ax, ax.get_legend()) for ax in f.axes if ax.get_legend()]
    sets = [(ax, *ax.get_legend_handles_labels()) for ax, _ in old]
    for _, g in old:
        g.remove()
    f.tight_layout()
    if sets:
        same = all([tr(x) for x in l] == [tr(x) for x in sets[0][2]] for _, _, l in sets)
        for ax, h, l in sets[:1] if same else sets:
            box = ax.get_position()
            x = 0.5 if same else (box.x0 + box.x1) / 2
            leg = f.legend(h, [tr(x_) for x_ in l], loc="upper center", bbox_to_anchor=(x, 0.02), ncol=len(l) if same else 1, handlelength=1.8)
            for m in leg.legend_handles:          # scatter markers: solid in the legend
                if hasattr(m, "get_marker") and m.get_marker() == "o" and m.get_alpha():
                    m.set(alpha=1, markersize=5)
    os.makedirs("report/figures", exist_ok=True)
    f.savefig(f"report/figures/{name}.pdf", bbox_inches="tight")
    f.savefig(f"report/figures/{name}.png", dpi=300, bbox_inches="tight")
