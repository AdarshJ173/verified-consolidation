"""Build the web edition of the paper into paper/site/.

    python paper/web/build_site.py      (run after pdflatex, which writes paper.aux)

The text comes from paper.tex through pandoc (citations with web/ieee.csl, math
as MathML). Figure, table, equation and section numbers are read from
paper.aux, so the web page and the PDF agree. Figures are inlined as SVG so
they use the page's fonts, and every chart gets a data table built from the
CSV that make_figures.py wrote next to it.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import tempfile

from bs4 import BeautifulSoup, NavigableString

WEB = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(WEB)
ROOT = os.path.dirname(PAPER)
FIG = os.path.join(PAPER, "figures")
OUT = os.path.join(PAPER, "site")

REPO = "https://github.com/AdarshJ173/verified-consolidation"
SITE = "https://adarshj173.github.io/verified-consolidation/"
TITLE = "Auditing What a Language Model Knows Against a Ledger of Truth"
SUBTITLE = "Per-Fact Forgetting Diagnostics and Compute-Matched Baselines for Writing Facts into Weights"
AUTHOR = "AdarshJ173"

WIDE = {"fig:arch", "fig:rag"}
NARROW = {"fig:states": "34rem", "fig:dfd": "30rem"}
DATA_LABELS = {  # csv column -> table header
    "fig_retention": None, "fig_pareto": None, "fig_latent": None,
    "fig_tradeoff": None, "fig_rag": None, "fig_sketch": None,
}
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV", "XV"]


# --------------------------------------------------------------------------- helpers
def read_aux():
    labels = {}
    for line in open(os.path.join(PAPER, "paper.aux"), encoding="utf-8"):
        m = re.match(r"\\newlabel\{([^}]+)\}\{\{(.*?)\}\{", line)
        if m and not m.group(1).endswith("@cref"):
            labels[m.group(1)] = re.sub(r"\\mbox\s*\{(.*)\}", r"\1", m.group(2)).strip()
    return labels


def equation_blocks(tex):
    """Labels of each display-math block, in order (align blocks carry several)."""
    blocks = []
    for m in re.finditer(r"\\begin\{(equation|align)\}(.*?)\\end\{\1\}", tex, re.S):
        blocks.append(re.findall(r"\\label\{([^}]+)\}", m.group(2)))
    return blocks


def inline_svg(path):
    svg = open(path, encoding="utf-8").read()
    svg = re.sub(r"<\?xml[^>]*\?>", "", svg)
    svg = re.sub(r"<!DOCTYPE[^>]*>", "", svg, flags=re.S)
    svg = re.sub(r"<!--.*?-->", "", svg, flags=re.S)
    # drop fixed sizes, keep viewBox, so CSS controls the width
    svg = re.sub(r'(<svg[^>]*?)\s(width|height)="[^"]*"', r"\1", svg, count=1)
    svg = re.sub(r'(<svg[^>]*?)\s(width|height)="[^"]*"', r"\1", svg, count=1)
    # make ids unique per figure (matplotlib reuses names like "patch_1")
    stem = os.path.splitext(os.path.basename(path))[0]
    svg = re.sub(r'id="([^"]+)"', lambda m: f'id="{stem}-{m.group(1)}"', svg)
    svg = re.sub(r'(xlink:href|href)="#([^"]+)"', lambda m: f'{m.group(1)}="#{stem}-{m.group(2)}"', svg)
    svg = re.sub(r"url\(#([^)]+)\)", lambda m: f"url(#{stem}-{m.group(1)})", svg)
    # Graphviz draws a white page polygon; let the plate show through instead
    svg = re.sub(r'<polygon fill="white" stroke="none"[^>]*/>', "", svg, count=1)
    return svg.replace("<svg", '<svg role="img" focusable="false"', 1)


def csv_table(name):
    path = os.path.join(FIG, "data", f"{name}.csv")
    if not os.path.exists(path):
        return None
    rows = list(csv.reader(open(path, encoding="utf-8")))
    head, body = rows[0], rows[1:]
    num = re.compile(r"^-?\d+(\.\d+)?$")
    h = "".join(f"<th>{html.escape(c.replace('_', ' '))}</th>" for c in head)
    b = "".join("<tr>" + "".join(
        f'<td class="{"num" if num.match(c) else ""}">{html.escape(c)}</td>' for c in r) + "</tr>" for r in body)
    return (f'<details class="data"><summary>Data table <span>{len(body)} rows</span></summary>'
            f'<div class="table-scroll"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'
            f'<a class="csv" href="data/{name}.csv" download>Download CSV</a></details>')


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


# --------------------------------------------------------------------------- build
def main():
    tex = open(os.path.join(PAPER, "paper.tex"), encoding="utf-8").read()
    labels = read_aux()
    eq_blocks = equation_blocks(tex)

    web_tex = re.sub(r"\\IEEEPARstart\{(\w)\}\{[^}]*\}", r"\1", tex)
    web_tex = web_tex.replace("\\balance", "")
    web_tex = web_tex.replace("\\begin{figure*}", "\\begin{figure}").replace("\\end{figure*}", "\\end{figure}")
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "paper.tex")
        open(src, "w", encoding="utf-8").write(web_tex)
        tmpl = os.path.join(tmp, "t.html")
        open(tmpl, "w").write('<div id="pd-abstract">$abstract$</div>\n<div id="pd-body">$body$</div>\n')
        out = subprocess.run(
            ["pandoc", src, "-f", "latex", "-t", "html5", "--citeproc",
             "--bibliography", os.path.join(PAPER, "refs.bib"), "--csl", os.path.join(WEB, "ieee.csl"),
             "--mathml", "--section-divs", "--shift-heading-level-by=1", "--wrap=none",
             "--metadata", "link-citations=true", "-s", "--template", tmpl],
            check=True, capture_output=True, text=True, cwd=PAPER).stdout
    soup = BeautifulSoup(out, "html.parser")
    abstract = soup.find(id="pd-abstract")
    body = soup.find(id="pd-body")

    # keywords
    kw = body.find(class_="IEEEkeywords")
    keywords = [k.strip() for k in kw.get_text(" ").split(",")] if kw else []
    if kw:
        kw.decompose()

    # cross-references: same numbers as the PDF
    for a in body.select("a[data-reference]"):
        lab = a["data-reference"]
        if lab in labels:
            n = labels[lab]
            a.string = f"({n})" if a.get("data-reference-type") == "eqref" else n

    # equations: number each display block
    for math, labs in zip(body.find_all("math", attrs={"display": "block"}), eq_blocks):
        nums = ", ".join(f"({labels[l]})" for l in labs if l in labels)
        wrap = soup.new_tag("div", attrs={"class": "eq"})
        if labs:
            wrap["id"] = labs[0]
            for extra in labs[1:]:
                anchor = soup.new_tag("span", attrs={"id": extra})
                wrap.append(anchor)
        math.replace_with(wrap)
        wrap.append(math)
        no = soup.new_tag("span", attrs={"class": "eqno"})
        no.string = nums
        wrap.append(no)
    # unwrap paragraphs that only hold an equation, so spacing is ours
    for p in body.find_all("p"):
        kids = [k for k in p.contents if not (isinstance(k, NavigableString) and not k.strip())]
        if len(kids) == 1 and getattr(kids[0], "name", None) == "div" and "eq" in kids[0].get("class", []):
            p.unwrap()

    # figures
    os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "data"), exist_ok=True)
    for fig in body.find_all("figure"):
        lab = fig.get("id", "")
        emb = fig.find(["embed", "img"])
        if not emb:
            continue
        name = os.path.splitext(os.path.basename(emb["src"]))[0]
        svg_path = os.path.join(FIG, f"{name}.svg")
        shutil.copy(svg_path, os.path.join(OUT, "figures", f"{name}.svg"))
        plate = BeautifulSoup(f'<div class="plate">{inline_svg(svg_path)}</div>', "html.parser")
        cap = fig.find("figcaption")
        alt = cap.get_text(" ", strip=True) if cap else name
        plate.find("svg")["aria-label"] = alt
        emb.replace_with(plate)
        fig["class"] = ["figure"] + (["wide"] if lab in WIDE else []) + (["diagram"] if name.startswith("diag") else [])
        if lab in NARROW:
            fig["style"] = f"--fig-max:{NARROW[lab]}"
        if cap and lab in labels:
            no = soup.new_tag("span", attrs={"class": "fig-no"})
            no.string = f"Fig. {labels[lab]}. "
            cap.insert(0, no)
        links = BeautifulSoup(
            f'<div class="fig-links"><a href="figures/{name}.svg">SVG</a>'
            f'<a href="{REPO}/blob/main/paper/figures/{"make_figures.py" if name.startswith("fig") else name + ".dot"}">source</a></div>',
            "html.parser")
        cap.append(links)
        if name.startswith("fig_"):
            t = csv_table(name)
            if t:
                shutil.copy(os.path.join(FIG, "data", f"{name}.csv"), os.path.join(OUT, "data", f"{name}.csv"))
                fig.append(BeautifulSoup(t, "html.parser"))

    # tables: number captions, wrap for scrolling
    for div in body.find_all("div", id=re.compile(r"^tab:")):
        lab = div["id"]
        table = div.find("table")
        cap = table.find("caption") if table else None
        if cap is not None and lab in labels:
            no = soup.new_tag("span", attrs={"class": "tab-no"})
            no.string = f"Table {labels[lab]}"
            cap.insert(0, no)
            cap.insert(1, soup.new_tag("br"))
        div["class"] = ["table-wrap"]
        if table:
            table.wrap(soup.new_tag("div", attrs={"class": "table-scroll"}))
        # the \parbox note under a table arrives as a following paragraph or in the div
        for p in div.find_all("p"):
            p["class"] = ["table-note"]
        nxt = div.find_next_sibling()
        if nxt is not None and nxt.name == "p" and not nxt.get_text(strip=True):
            empty, nxt = nxt, nxt.find_next_sibling()
            empty.decompose()
        if nxt is not None and nxt.name == "p" and nxt.get_text(strip=True).startswith("Percent"):
            nxt["class"] = ["table-note"]
            div.append(nxt.extract())

    # sections: IEEE numbering (I, II, ... and A, B, ...) and a hash chain over the paper
    toc, chain, prev = [], [], "0" * 64
    sec_i = sub_i = 0
    for sec in body.find_all("section", recursive=True):
        h = sec.find(["h2", "h3"], recursive=False)
        if not h:
            continue
        text = h.get_text(" ", strip=True)
        unnumbered = "unnumbered" in sec.get("class", []) or "unnumbered" in h.get("class", [])
        if h.name == "h2":
            if not unnumbered:
                sec_i += 1
                sub_i = 0
                num = ROMAN[sec_i - 1]
            else:
                num = ""
            content = sec.get_text(" ", strip=True)
            prev = hashlib.sha256((prev + content).encode()).hexdigest()
            chain.append((num or "·", text, prev))
            sid = sec.get("id") or slug(text)
            sec["id"] = sid
            meta = soup.new_tag("div", attrs={"class": "entry"})
            meta.string = f"entry {len(chain):02d} · sha256 {prev[:12]}"
            h.insert_before(meta)
            if num:
                n = soup.new_tag("span", attrs={"class": "secno"})
                n.string = num
                h.insert(0, n)
            toc.append((sid, num, text, []))
        else:
            sub_i += 1
            letter = chr(ord("A") + sub_i - 1)
            sid = sec.get("id") or slug(text)
            sec["id"] = sid
            if not unnumbered and toc and toc[-1][1]:
                n = soup.new_tag("span", attrs={"class": "secno"})
                n.string = letter
                h.insert(0, n)
            if toc:
                toc[-1][3].append((sid, letter, text))

    # references heading
    refs = body.find(id="refs")
    if refs:
        sec = soup.new_tag("section", attrs={"id": "references", "class": "references"})
        h = soup.new_tag("h2")
        h.string = "References"
        refs.wrap(sec)
        sec.insert(0, h)
        toc.append(("references", "", "References", []))

    head_hash = prev
    toc_html = "".join(
        f'<li><a href="#{sid}"><span class="n">{num}</span>{html.escape(t)}</a>'
        + ("<ol>" + "".join(f'<li><a href="#{s}">{html.escape(tt)}</a></li>' for s, _l, tt in subs) + "</ol>" if subs else "")
        + "</li>" for sid, num, t, subs in toc)

    bibtex = """@misc{adarshj173_2026_vcon,
  author       = {AdarshJ173},
  title        = {Auditing What a Language Model Knows Against a Ledger of Truth:
                  Per-Fact Forgetting Diagnostics and Compute-Matched
                  Baselines for Writing Facts into Weights},
  year         = {2026},
  howpublished = {\\url{https://adarshj173.github.io/verified-consolidation/}},
  note         = {Code: https://github.com/AdarshJ173/verified-consolidation, v0.1.0}
}"""

    page = open(os.path.join(WEB, "template.html"), encoding="utf-8").read()
    built = dt.date.today().isoformat()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    abstract_html = "".join(str(c) for c in abstract.contents).strip()
    desc = re.sub(r"\s+", " ", abstract.get_text(" ", strip=True))[:300].rsplit(" ", 1)[0] + "…"
    jsonld = json.dumps({
        "@context": "https://schema.org", "@type": "ScholarlyArticle",
        "headline": TITLE, "alternativeHeadline": SUBTITLE,
        "author": {"@type": "Person", "name": AUTHOR, "url": "https://github.com/AdarshJ173"},
        "datePublished": "2026-12-14", "keywords": keywords, "url": SITE,
        "codeRepository": REPO, "license": "https://opensource.org/licenses/MIT",
        "encoding": {"@type": "MediaObject", "contentUrl": SITE + "paper.pdf", "encodingFormat": "application/pdf"},
    }, ensure_ascii=False)
    chain_html = "".join(
        f'<li><span class="cn">{html.escape(n)}</span><span class="ct">{html.escape(t)}</span><code>{h[:16]}</code></li>'
        for n, t, h in chain)
    repl = {
        "{{TITLE}}": html.escape(TITLE), "{{SUBTITLE}}": html.escape(SUBTITLE), "{{AUTHOR}}": AUTHOR,
        "{{DESC}}": html.escape(desc), "{{ABSTRACT}}": abstract_html,
        "{{KEYWORDS}}": "".join(f"<li>{html.escape(k)}</li>" for k in keywords),
        "{{TOC}}": toc_html, "{{BODY}}": "".join(str(c) for c in body.contents),
        "{{BIBTEX}}": html.escape(bibtex), "{{BUILT}}": built, "{{COMMIT}}": commit or "main",
        "{{HEAD}}": head_hash, "{{HEAD_SHORT}}": head_hash[:12], "{{CHAIN}}": chain_html,
        "{{JSONLD}}": jsonld, "{{REPO}}": REPO, "{{SITE}}": SITE,
    }
    for k, v in repl.items():
        page = page.replace(k, v)

    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, "index.html"), "w", encoding="utf-8").write(page)
    for f in ("style.css", "app.js", "favicon.svg"):
        shutil.copy(os.path.join(WEB, f), os.path.join(OUT, f))
    shutil.copytree(os.path.join(WEB, "fonts"), os.path.join(OUT, "fonts"), dirs_exist_ok=True)
    shutil.copy(os.path.join(PAPER, "paper.pdf"), os.path.join(OUT, "paper.pdf"))
    for name in ("diag_architecture", "diag_dfd", "diag_states"):
        shutil.copy(os.path.join(FIG, f"{name}.svg"), os.path.join(OUT, "figures", f"{name}.svg"))
    open(os.path.join(OUT, ".nojekyll"), "w").close()
    print(f"wrote {OUT}/index.html ({len(page) // 1024} KiB), head {head_hash[:12]}")


if __name__ == "__main__":
    main()
