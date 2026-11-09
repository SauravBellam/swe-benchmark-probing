"""Assemble one zip per venue in paper/dist/: the compiled PDF plus the exact sources that produce it (main file, numbers,
bibliography, .bbl, sections, tables, figures, style files). Run after `make all` from paper/:
  python3 scripts/make_dist.py"""
import os, shutil, zipfile

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(P, "dist"); os.makedirs(D, exist_ok=True)
COMMON = ["numbers.tex", "refs.bib"]
DIRS = ["sections", "tables", "figures"]
BUILDS = {
    "arxiv_submission": ("arxiv", "main_arxiv", ["acl.sty", "acl_natbib.bst"], "arxiv.pdf"),
    "acl_arr_submission": ("arr", "main_arr", ["acl.sty", "acl_natbib.bst"], "arr_submission.pdf"),
    "aaai27_agenticse_workshop_submission": ("aaai", "main_aaai", ["aaai2027.sty", "aaai2027.bst"], "aaai27_agenticse_submission.pdf"),
    "icse27_src_abstract": ("src", "main_icse_src", [], "icse27_src_abstract.pdf"),
    "issta27_submission": ("issta", "main_issta", [], "issta27_submission.pdf"),
}


def add_tree(z, src, arc):
    for root, _, files in os.walk(src):
        for f in sorted(files):
            full = os.path.join(root, f); z.write(full, os.path.join(arc, os.path.relpath(full, src)))


for name, (build, main, styles, pdfname) in BUILDS.items():
    pdf = os.path.join(P, "build", build, main + ".pdf"); bbl = os.path.join(P, "build", build, main + ".bbl")
    if not os.path.exists(pdf): print("skip", name, "(no pdf; run make first)"); continue
    out = os.path.join(D, name + ".zip")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(pdf, pdfname)
        z.write(os.path.join(P, main + ".tex"), f"source/{main}.tex")
        if os.path.exists(bbl): z.write(bbl, f"source/{main}.bbl")
        for f in COMMON + styles: z.write(os.path.join(P, f), f"source/{f}")
        for d in DIRS: add_tree(z, os.path.join(P, d), f"source/{d}")
        z.write(os.path.join(P, "README.md"), "source/README.md")
    print(out, f"{os.path.getsize(out) / 1e6:.1f} MB")

# ICLR blogposts track: the post, its assets and bibliography, laid out as in the iclr-blogposts/2027 repository
blog = os.path.join(P, "blogpost"); out = os.path.join(D, "iclr27_blogpost.zip")
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    add_tree(z, blog, "")
print(out, f"{os.path.getsize(out) / 1e6:.1f} MB")
