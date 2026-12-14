"""LaTeX tables and numbers for report/main.tex, generated from results/*.csv. Writes report/tables/*.tex.

Per method family (e.g. p16_full -> p16_full_s0, _s1, _s2): mean over the 26 clips per seed, then mean +- std over
seeds (std only when there is more than one seed). Columns follow the paper's Table 1 (Text-Align, Frame-Con,
Motion-Fidelity, Frame-LPIPS = LPIPS(edit, source)) plus our trajectory error and object-region metrics.

  tables/main.tex      Table 1: all methods on the 26 pairs, paper rows for reference
  tables/ablation.tex  Table 2: SSM ablation (whole-frame and object-region motion), paper rows for reference
  tables/strong.tex    Table 3: strong-edit analysis (no mask), if those runs exist
  tables/numbers.tex   \\newcommand macros for numbers quoted in the text
Usage: python scripts/make_report_tables.py
"""
import csv, math, statistics as st
from pathlib import Path

R = Path("results")
OUT = Path("report/tables"); OUT.mkdir(parents=True, exist_ok=True)
PAPER = {  # DreamMotion Table 1 / Table 3 (Zeroscope): text_align, frame_con, motion fidelity, frame-LPIPS
    "TokenFlow": (0.7813, 0.9576, 0.9184, 0.3427),
    "DreamMotion (full)": (0.8209, 0.9726, 0.9259, 0.3042),
    "w/o S-SSM + T-SSM": (0.8202, 0.9648, 0.8426, 0.3247),
    "w/o T-SSM": (0.8114, 0.9567, 0.9011, 0.3186),
}


def col(fn, key):
    if not fn.exists():
        return None
    v = [float(r[key]) for r in csv.DictReader(open(fn)) if r.get(key) not in (None, "", "nan")]
    v = [x for x in v if not math.isnan(x)]
    return st.mean(v) if v else None


def tags(fam):
    """p16_full -> existing tags p16_full_s0.. ; a tag without seeds is returned as is."""
    t = [f"{fam}_s{k}" for k in range(3) if (R / f"{fam}_s{k}.csv").exists()]
    return t or ([fam] if (R / f"{fam}.csv").exists() else [])


def metric(fam, name):
    src = {"ta": ("paper_", "text_align"), "fc": ("paper_", "frame_con"), "lp": ("paper_", "lpips_src"),
           "mf": ("motion_", "mf_dmt"), "te": ("motion_", "track_err_px"),
           "mfo": ("motionobj_", "mf_obj"), "teo": ("motionobj_", "track_err_obj"), "mfb": ("motionobj_", "mf_bg"),
           "ct": ("", "clip_t")}[name]
    vals = [col(R / f"{src[0]}{t}.csv", src[1]) for t in tags(fam)]
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None, 0
    return st.mean(vals), (st.stdev(vals) if len(vals) > 1 else None), len(vals)


def fmt(fam, name, nd=3, best=None):
    m, s, n = metric(fam, name)
    if m is None:
        return "--"
    txt = f"{m:.{nd}f}" if s is None else f"{m:.{nd}f}\\,$\\pm$\\,{s:.{nd}f}"
    return f"\\textbf{{{txt}}}" if best == fam else txt


def seeds(fam):
    return len(tags(fam))


def best_of(fams, name, low=False):
    vals = {f: metric(f, name)[0] for f in fams if metric(f, name)[0] is not None}
    return (min if low else max)(vals, key=vals.get) if vals else None


# ---------------- Table 1 ----------------
MAIN = [("Baselines", [("DDIM inversion + word swap", "p16_ddim_swap"), ("TokenFlow~\\cite{geyer2024tokenflow}", "p16_tokenflow")]),
        ("Reproduction", [("V-DDS only (w/o SSM)", "p16_dds"), ("V-DDS + S-SSM", "p16_sssm"), ("Full (V-DDS + S/T-SSM)", "p16_full")]),
        ("Extension", [("VSD (lr 0.1)", "p16_vsd01"), ("SDI-style inverted noise", "p16_sdi")])]
fams = [f for _, rows in MAIN for _, f in rows]
best = {k: best_of(fams, k, low=k in ("lp", "te")) for k in ("ta", "fc", "mf", "lp", "te")}
L = ["\\begin{tabular}{llcccccc}", "\\toprule",
     "& Method & seeds & Text-Align $\\uparrow$ & Frame-Con $\\uparrow$ & Motion-Fid.\\ $\\uparrow$ & Frame-LPIPS $\\downarrow$ & Track err.\\ (px) $\\downarrow$ \\\\",
     "\\midrule",
     f"& Source video (no edit) & -- & {col(R / 'paper_p16_full_s0.csv', 'src_text_align'):.3f} & {col(R / 'paper_p16_full_s0.csv', 'src_frame_con'):.3f} & 1 & 0 & 0 \\\\"]
for group, rows in MAIN:
    L.append("\\midrule")
    for i, (name, fam) in enumerate(rows):
        head = f"\\multirow{{{len(rows)}}}{{*}}{{{group}}}" if i == 0 else ""
        L.append(f"{head} & {name} & {seeds(fam)} & " + " & ".join(fmt(fam, k, 2 if k == 'te' else 3, best[k]) for k in ("ta", "fc", "mf", "lp", "te")) + " \\\\")
L += ["\\midrule", "\\multirow{2}{*}{Paper~\\cite{jeong2024dreammotion}}"]
for i, k in enumerate(("TokenFlow", "DreamMotion (full)")):
    a = PAPER[k]
    L.append(f"{'' if i == 0 else ''} & {k} & -- & {a[0]:.3f} & {a[1]:.3f} & {a[2]:.3f} & {a[3]:.3f} & -- \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
(OUT / "main.tex").write_text("\n".join(L) + "\n")

# ---------------- Table 2: ablation ----------------
ABL = [("V-DDS only", "p16_dds", "w/o S-SSM + T-SSM"), ("V-DDS + S-SSM", "p16_sssm", "w/o T-SSM"),
       ("Full", "p16_full", "DreamMotion (full)"), ("IMP (relaxed SSM)", "p16_imp", None)]
L = ["\\begin{tabular}{lcccc|c}", "\\toprule",
     "Variant & Frame-LPIPS $\\downarrow$ & Motion-Fid.\\ $\\uparrow$ & Track err.\\ $\\downarrow$ & Obj.\\ track err.\\ $\\downarrow$ & Paper MF \\\\",
     "\\midrule"]
for name, fam, pk in ABL:
    if not tags(fam):
        continue
    p = PAPER.get(pk) if pk else None
    L.append(f"{name} & {fmt(fam, 'lp')} & {fmt(fam, 'mf')} & {fmt(fam, 'te', 2)} & {fmt(fam, 'teo', 2)} & "
             + (f"{p[2]:.3f}" if p else "--") + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
(OUT / "ablation.tex").write_text("\n".join(L) + "\n")

# ---------------- Table 3: strong edit ----------------
STRONG = [("V-DDS only", "se_dds"), ("Full", "se_full"), ("IMP (relaxed SSM)", "se_imp")]
if any(tags(f) for _, f in STRONG):
    L = ["\\begin{tabular}{lcccc}", "\\toprule",
         "No mask & Text-Align $\\uparrow$ & Frame-LPIPS $\\downarrow$ & Motion-Fid.\\ $\\uparrow$ & Obj.\\ track err.\\ $\\downarrow$ \\\\",
         "\\midrule"]
    for name, fam in STRONG:
        if tags(fam):
            L.append(f"{name} & {fmt(fam, 'ta')} & {fmt(fam, 'lp')} & {fmt(fam, 'mf')} & {fmt(fam, 'teo', 2)} \\\\")
    L += ["\\midrule", f"V-DDS only, masked & {fmt('p16_dds', 'ta')} & {fmt('p16_dds', 'lp')} & {fmt('p16_dds', 'mf')} & {fmt('p16_dds', 'teo', 2)} \\\\",
          "\\bottomrule", "\\end{tabular}"]
    (OUT / "strong.tex").write_text("\n".join(L) + "\n")


# ---------------- numbers for the text ----------------
def per_clip(fam, pre, key):
    """per-clip value averaged over the family's seeds"""
    d = {}
    for t in tags(fam):
        fn = R / f"{pre}{t}.csv"
        if fn.exists():
            for r in csv.DictReader(open(fn)):
                d.setdefault(r["seq"], []).append(float(r[key]))
    return {k: st.mean(v) for k, v in d.items()}


def sign(a_fam, b_fam, pre, key):
    """two-sided sign test that a < b per clip; returns (wins, n, p as LaTeX)"""
    a, b = per_clip(a_fam, pre, key), per_clip(b_fam, pre, key)
    common = [s for s in a if s in b]; n = len(common); w = sum(a[s] < b[s] for s in common)
    if not n:
        return "??", "??", "??"
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(max(w, n - w), n + 1)) / 2 ** n)
    m, e = f"{p:.0e}".split("e")
    return str(w), str(n), (f"{p:.2f}" if p >= 0.01 else f"{int(m)}\\times10^{{{int(e)}}}")


wins, n, p = sign("p16_full", "p16_dds", "paper_", "lpips_src")
macros = {
    "nPairs": "26", "ssmWins": wins, "ssmN": n, "ssmP": p,
    "srcTA": f"{col(R / 'paper_p16_full_s0.csv', 'src_text_align'):.3f}",
}
for fam, key in [("p16_full", "Full"), ("p16_dds", "Dds"), ("p16_sssm", "Sssm"), ("p16_imp", "Imp"), ("p16_tokenflow", "Tf"),
                 ("p16_ddim_swap", "Ddim"), ("p16_vsd01", "Vsd"), ("p16_sdi", "Sdi"), ("se_dds", "SeDds"), ("se_full", "SeFull"), ("se_imp", "SeImp")]:
    for m in ("ta", "fc", "mf", "lp", "te", "mfo", "teo", "mfb"):
        v = metric(fam, m)[0]
        macros[f"{m}{key}"] = ("\\textcolor{red}{??}" if v is None else f"{v:.2f}" if m in ("te", "teo") else f"{v:.3f}")
for name, a_, b_, pre, key in [("ssmTrack", "p16_full", "p16_dds", "motion_", "track_err_px"),
                               ("ssmObj", "p16_full", "p16_dds", "motionobj_", "track_err_obj"),
                               ("impObj", "p16_imp", "p16_dds", "motionobj_", "track_err_obj"),
                               ("seImpLp", "se_imp", "se_dds", "paper_", "lpips_src"),
                               ("seImpObj", "se_imp", "se_dds", "motionobj_", "track_err_obj"),
                               ("seImpMf", "se_dds", "se_imp", "motion_", "mf_dmt")]:  # last: wins = clips where IMP has higher MF
    w_, n_, p_ = sign(a_, b_, pre, key)
    macros[f"{name}Wins"], macros[f"{name}P"] = w_, p_
(OUT / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))
print("wrote", sorted(p.name for p in OUT.glob("*.tex")))
print(f"SSM sign test (seed-averaged): Full < V-DDS LPIPS in {wins}/{n} clips, p={p}")
