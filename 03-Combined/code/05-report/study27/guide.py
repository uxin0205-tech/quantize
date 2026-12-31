"""Share four readable Markdown sources across GitHub, PDF and the offline reader."""

import re
from dataclasses import dataclass
from pathlib import Path

from .share import C, M, Y

PROJECT = Path(__file__).resolve().parents[3]
TOPICS = {
    "home": "量化入門",
    "yolo": "01　YOLO",
    "mamba": "02　MambaPose",
    "system": "03　兩者串接",
}
SITES = {"home": "", "yolo": Y, "mamba": M, "system": C}
NAMES = {
    "home": "intro basics scores",
    "yolo": "yweights yselect ywalk yscreen yformal ylearn yqat",
    "mamba": "mweights mscan merrors mselect mwalk mscreen mformal mqat mlearn mresult",
    "system": "cpath cbudget cqat cproxy clut ccontribution",
}
ORDER = [name for group in NAMES.values() for name in group.split()]
ADDENDA = {
    "yqat": ("fusion", "people", "repair"),
    "mqat": ("ochuman",),
    "mlearn": ("grid", "cell"),
    "cbudget": ("overview",),
    "cqat": ("pairs",),
    "clut": ("hardware", "shifts", "placement"),
    "ccontribution": ("conclusion",),
}
FULL_PAGES = len(ORDER) + sum(len(names) for names in ADDENDA.values())
PATTERN = re.compile(r"<!-- guide ([a-z]+) -->\n(.*?)\n<!-- /guide -->", re.DOTALL)


@dataclass(frozen=True)
class Page:
    code: str
    tab: str
    title: str
    lead: str
    body: tuple


def method_label(area, token):
    """YOLO's compensation labels differ from its immutable experiment IDs."""
    if area == Y:
        if re.fullmatch(r"p[3-7]", token):
            return "C" + token[1]
        if re.fullmatch(r"c[3-7]", token):
            return token + "（組內）"
    return token.upper()


def config_label(area, key):
    return " / ".join(method_label(area, part) for part in key.split("_"))


def plain(s):
    return s.replace("**", "")


def element(s, area):
    if s.startswith("### "):
        return "heading", s[4:]
    if s.startswith("> "):
        return "notice", s[2:]
    if s.startswith("!["):
        hit = re.fullmatch(r"!\[([^\]]+)\]\(([^)]+)\)", s)
        if not hit:
            raise ValueError(s)
        alt, path = hit.groups()
        site, folder, name = (Path(area) / path).parts
        if (
            site not in (Y, M, C)
            or folder != "figures"
            or not re.fullmatch(r"[a-z0-9-]+\.svg", name)
        ):
            raise ValueError(path)
        return "image", (alt, site + "/" + name)
    if s.startswith("|"):
        rows = [[c.strip() for c in line[1:-1].split("|")] for line in s.splitlines()]
        if not all(len(r) == len(rows[0]) for r in rows) or not all(
            re.fullmatch(r":?-+:?", x) for x in rows[1]
        ):
            raise ValueError(s)
        return "table", (rows[0], rows[2:])
    if "\n" in s or "](" in s or s.startswith("#") or s.count("**") % 2:
        raise ValueError(("Unsupported format", s))
    return "body", s


def chapters(project=PROJECT):
    pages = {}
    for tab, site in SITES.items():
        md = (project / site / "README.md").read_text(encoding="utf-8")
        sections = PATTERN.findall(md)
        if [k for k, _ in sections] != NAMES[tab].split():
            raise ValueError(("Check report sections", tab))
        for name, source in sections:
            title, lead, *body = source.strip().split("\n\n")
            if not title.startswith("## ") or element(lead, site)[0] != "body":
                raise ValueError(name)
            pages[name] = Page(
                name, tab, title[3:], lead, tuple(element(s, site) for s in body)
            )
    return pages


def reading_order(book, primer=None):
    from functools import partial

    for topic, page in chapters(primer if primer is not None else PROJECT).items():
        yield partial(pdf_page, book, page)
        for name in ADDENDA.get(topic, ()):
            if primer is None or name in book.doc.supplements:
                yield getattr(book, name)


def pdf_page(book, page):
    from study_pdf import INK, WIDTH

    book.begin(TOPICS[page.tab], page.title, plain(page.lead))
    for kind, x in page.body:
        if kind == "heading":
            book.heading(x)
        elif kind == "notice":
            book.notice(plain(x))
        elif kind == "body":
            book.paragraph(plain(x), 11.2, INK, 11)
        elif kind == "image":
            book.chart(x[1])
        elif kind == "table":
            header, rows = x
            # Ask Pango for the same font metrics as the rendered table.
            for size in (9.8, 9.5, 9.2, 9, 8.8, 8.6, 8.4, 8.2):
                widths = [
                    max(book.label(-1800, -1800, c, size, INK, True)[0] for c in col)
                    + 13
                    for col in zip(header, *rows, strict=True)
                ]
                if sum(widths) <= WIDTH:
                    break
            else:
                raise ValueError(("Wide table", page.code, header, widths))
            pad = (WIDTH - sum(widths)) / len(widths)
            book.table(header, rows, [x + pad for x in widths], row=23, sz=size)
    book.finish()
