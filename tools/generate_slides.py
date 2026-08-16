"""Generate classroom .pptx slides from the Data Science Notes parts.

Usage:
    python generate_slides.py            # generates slides/Part N - <Title>.pptx for Parts 1-9
                                         # (Part 9 becomes a classroom-activity deck)

Requirements:
    pip install python-pptx
"""

import glob
import re

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

# ----------------------------------------------------------------------------
# Palette / layout constants
# ----------------------------------------------------------------------------
PRIMARY = RGBColor(0x1F, 0x3A, 0x5F)   # dark blue
ACCENT = RGBColor(0x2E, 0x86, 0xAB)    # teal
LIGHT = RGBColor(0xEA, 0xF0, 0xF6)     # light blue-grey
DARK = RGBColor(0x33, 0x33, 0x33)      # body text
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREY = RGBColor(0x8A, 0x94, 0xA3)      # footer grey

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)

FONT = "Calibri"

AUTHOR = "Dr. Muhammad Nadeem Majeed — University of the Punjab"
SOURCE = "Data Science Notes (BS Data Science)"

# Exercise-type badge colours for the Part 9 classroom-activity deck
TYPE_COLORS = {
    "Conceptual": ACCENT,
    "Coding": PRIMARY,
    "Challenge": RGBColor(0xC0, 0x4E, 0x2E),  # burnt orange — expert level
}

# Section headings that are not real sections (embedded report example in Part 7)
IGNORE_SECTIONS = {
    "Executive Summary", "Executive Summary: Customer Churn Analysis",
    "Problem Statement", "Methodology", "Key Findings",
    "Limitations", "Recommendations",
}


def clean_md(text):
    """Strip markdown markup from a line."""
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)   # links -> label
    text = re.sub(r"[*_`#>]", "", text)                     # emphasis / code / hashes
    return text.strip()


def split_terms(text):
    """Extract '**Term**: definition' pairs from a paragraph."""
    pairs = re.findall(r"\*\*([^*]+?)\*\*\s*[:.\-\u2013\u2014]\s*(.+)", text)
    out = []
    for term, definition in pairs:
        term = term.strip()
        definition = definition.strip()
        if not term or len(definition) < 3:
            continue
        if term.lower() in ("simple explanation", "simple example", "expert example",
                            "key concepts", "simple definition", "note to students",
                            "how to use", "what you will learn", "suggested reading order",
                            "before you start", "summary"):
            continue
        out.append((term, definition))
    return out


def truncate(text, limit, boundary=True):
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[:limit]
    if boundary:
        idx = max(cut.rfind(". "), cut.rfind(", "), cut.rfind("; "), cut.rfind(" — "))
        if idx > limit * 0.5:
            cut = cut[: idx + 1]
    return cut.rstrip() + " …"


# ----------------------------------------------------------------------------
# Markdown parsing
# ----------------------------------------------------------------------------
def parse_part(path):
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()

    title = ""
    sections = []
    cur = None
    in_code = False

    for raw in lines:
        line = raw.rstrip()
        if line.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue

        m = re.match(r"^# (.+)$", line)
        if m and not title:
            title = clean_md(m.group(1))
            continue

        m = re.match(r"^## (.+)$", line)
        if m:
            if cur is not None:
                sections.append(cur)
            heading = clean_md(m.group(1))
            cur = {"heading": heading, "items": []}
            continue

        m = re.match(r"^### (.+)$", line)
        if m:
            if cur is not None:
                cur["items"].append(("sub", clean_md(m.group(1))))
            continue

        if cur is None:
            continue

        stripped = line.strip()
        if not stripped:
            continue

        # keep the raw line (markdown bold markers are needed later);
        # table lines are grouped into tables in the second pass below
        cur["items"].append(("p", stripped))

    if cur is not None:
        sections.append(cur)

    # second pass: group markdown tables (they appear as consecutive | lines)
    for sec in sections:
        grouped = []
        i = 0
        items = sec["items"]
        while i < len(items):
            kind, val = items[i]
            if kind == "p" and val.startswith("|"):
                rows = [val]
                j = i + 1
                while j < len(items) and items[j][0] == "p" and items[j][1].startswith("|"):
                    rows.append(items[j][1])
                    j += 1
                grouped.append(("table", rows))
                i = j
            else:
                grouped.append((kind, val))
                i += 1
        sec["items"] = grouped

    return title, [s for s in sections if s["heading"] not in IGNORE_SECTIONS]


def parse_md_table(rows):
    """Convert markdown table rows into a list of cell lists."""
    out = []
    for i, row in enumerate(rows):
        cells = [clean_md(c) for c in row.strip().strip("|").split("|")]
        if i == 1:  # separator row: |---|---|
            continue
        out.append(cells)
    return out


def parse_exercises(path):
    """Parse Part 9 (Exercises & Solutions) into per-part exercise sets.

    Returns a list of dicts:
        {"title": str,
         "exercises": [{"num", "type", "prompt", "code"}],
         "solutions": {num: {"text", "code"}},
         "tips": [(term, definition)]}   # Answer Bank Tips bullets
    """
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()

    parts = []
    cur = None
    in_code = False
    code_buf = []
    last = None  # ("ex" | "sol", num) — the item a code block belongs to

    def flush_code():
        nonlocal code_buf, last
        code = "\n".join(code_buf).strip()
        code_buf = []
        if not code or not last:
            return
        kind, num = last
        if kind == "ex":
            for ex in cur["exercises"]:
                if ex["num"] == num:
                    ex["code"] = (ex["code"] + "\n\n" + code).strip() if ex["code"] else code
                    break
        elif num in cur["solutions"]:
            old = cur["solutions"][num]["code"]
            cur["solutions"][num]["code"] = (old + "\n\n" + code).strip() if old else code

    for raw in lines:
        line = raw.rstrip()
        if line.startswith("```"):
            in_code = not in_code
            if not in_code:
                flush_code()
            continue
        if in_code:
            code_buf.append(line)
            continue

        m = re.match(r"^## (.+)$", line)
        if m:
            cur = {"title": clean_md(m.group(1)),
                   "exercises": [], "solutions": {}, "tips": []}
            parts.append(cur)
            continue
        if cur is None:
            continue

        # exercise line:  **1.1 [Conceptual]** prompt...
        m = re.match(r"^\*\*(\d+\.\d+)\s*\[([^\]]+)\]\*\*\s*(.+)$", line)
        if m:
            cur["exercises"].append({"num": m.group(1), "type": m.group(2),
                                     "prompt": clean_md(m.group(3)), "code": ""})
            last = ("ex", m.group(1))
            continue

        # solution line:  **1.1** answer...  (may be code-only: **2.2**)
        m = re.match(r"^\*\*(\d+\.\d+)\*\*\s*(.*)$", line)
        if m:
            cur["solutions"][m.group(1)] = {"text": clean_md(m.group(2)), "code": ""}
            last = ("sol", m.group(1))
            continue

        # Answer Bank Tips bullet:  - **Show your reasoning**: ...
        m = re.match(r"^-\s+(.+)$", line)
        if m:
            pairs = split_terms(m.group(1))
            if pairs:
                cur["tips"].append(pairs[0])

    return parts


# ----------------------------------------------------------------------------
# Section content helpers
# ----------------------------------------------------------------------------
def sub_items(items, subname):
    """Yield raw values that follow the given ### heading."""
    grab = False
    for kind, val in items:
        if kind == "sub":
            grab = subname.lower() in val.lower()
            continue
        if kind == "p" and grab:
            yield val


def first_text(items, subname, limit=220):
    parts = [clean_md(v) for v in sub_items(items, subname)]
    return truncate(" ".join(parts), limit)


def terms_of(items):
    out = []
    for kind, val in items:
        if kind == "p":
            out.extend(split_terms(val))
    # clean + dedupe, keep order
    seen = set()
    uniq = []
    for term, definition in out:
        term = clean_md(term)
        definition = clean_md(definition)
        if term and term not in seen:
            seen.add(term)
            uniq.append((term, definition))
    return uniq


def tables_of(items, max_count=2):
    """Return qualifying tables from a section (one slide per table)."""
    out = []
    for kind, val in items:
        if kind != "table":
            continue
        table = parse_md_table(val)
        if len(table) >= 2 and len(table) <= 8 and len(table[0]) <= 5:
            out.append(table)
        if len(out) >= max_count:
            break
    return out


def bullets_of(items, subname, n=4):
    """Plain bullets from a Simple Example / explanation area."""
    out = []
    for val in sub_items(items, subname):
        if re.match(r"^-\s+", val) and not re.match(r"^-{3,}\s*$", val):
            out.append(clean_md(re.sub(r"^-\s+", "", val)))
    return out[:n]


def subsection_terms(items, limit=150):
    """Pair each ### sub-heading with the Simple Explanation that follows it.
    Used when a section has no bold-term definitions (e.g. data-type lists)."""
    out = []
    current = None
    for kind, val in items:
        if kind == "sub":
            current = clean_md(val)
        elif kind == "p" and current:
            m = re.match(r"\*\*Simple Explanation\*\*\s*:\s*(.+)", val)
            if m:
                out.append((current, truncate(clean_md(m.group(1)), limit)))
                current = None  # only the first explanation per sub-heading
        elif kind == "table":
            current = None
    return out


def section_full_text(items):
    """Full readable text of a section (prose + table contents), used as
    speaker notes so the instructor has the complete source material."""
    parts = []
    for kind, val in items:
        if kind == "p" and not val.startswith("|"):
            parts.append(clean_md(val))
        elif kind == "table":
            for row in parse_md_table(val):
                parts.append(" | ".join(clean_md(c) for c in row))
    return "\n".join(p for p in parts if p)


# ----------------------------------------------------------------------------
# Slide builders
# ----------------------------------------------------------------------------
class Deck:
    def __init__(self, part_num, title, subtitle):
        self.prs = Presentation()
        self.prs.slide_width = SLIDE_W
        self.prs.slide_height = SLIDE_H
        self.blank = self.prs.slide_layouts[6]
        self.part_num = part_num
        self.title = title
        self.subtitle = subtitle
        self.n = 0

    def _slide(self):
        self.n += 1
        return self.prs.slides.add_slide(self.blank)

    def _footer(self, slide):
        tb = slide.shapes.add_textbox(Inches(0.6), Inches(7.08), Inches(12.1), Inches(0.35))
        p = tb.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.RIGHT
        r = p.add_run()
        r.text = f"{self.title}  |  {AUTHOR}"
        r.font.name = FONT
        r.font.size = Pt(10)
        r.font.color.rgb = GREY

    def _top_bar(self, slide):
        bar = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, 0, 0, self.prs.slide_width, Inches(0.14))
        bar.fill.solid()
        bar.fill.fore_color.rgb = ACCENT
        bar.line.fill.background()

    def _notes(self, slide, text):
        """Attach speaker notes to a slide (creates the notes pane)."""
        if text:
            slide.notes_slide.notes_text_frame.text = text

    def title_slide(self):
        s = self._slide()
        bg = s.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, 0, 0, self.prs.slide_width, self.prs.slide_height)
        bg.fill.solid()
        bg.fill.fore_color.rgb = PRIMARY
        bg.line.fill.background()

        tb = s.shapes.add_textbox(Inches(0.9), Inches(2.0), Inches(11.5), Inches(1.6))
        p = tb.text_frame.paragraphs[0]
        r = p.add_run()
        r.text = f"Part {self.part_num}"
        r.font.name = FONT
        r.font.size = Pt(28)
        r.font.color.rgb = ACCENT
        r.font.bold = True

        tb = s.shapes.add_textbox(Inches(0.9), Inches(2.8), Inches(11.5), Inches(1.8))
        p = tb.text_frame.paragraphs[0]
        r = p.add_run()
        r.text = self.title
        r.font.name = FONT
        r.font.size = Pt(44)
        r.font.bold = True
        r.font.color.rgb = WHITE

        tb = s.shapes.add_textbox(Inches(0.9), Inches(4.7), Inches(11.5), Inches(1.0))
        p = tb.text_frame.paragraphs[0]
        r = p.add_run()
        r.text = self.subtitle
        r.font.name = FONT
        r.font.size = Pt(18)
        r.font.color.rgb = LIGHT

        tb = s.shapes.add_textbox(Inches(0.9), Inches(6.4), Inches(11.5), Inches(0.5))
        p = tb.text_frame.paragraphs[0]
        r = p.add_run()
        r.text = AUTHOR
        r.font.name = FONT
        r.font.size = Pt(14)
        r.font.color.rgb = GREY

        self._notes(
            s,
            f"Welcome to {self.title}.\n\n"
            "Opening the lecture:\n"
            "• Introduce yourself and the course structure — this is one of eight decks, "
            "one per part of the Data Science Notes.\n"
            "• The next slide, \"What You Will Learn\", shows today's agenda.\n"
            "• Every numbered section here matches the section of the same name in the notes file.\n"
            "• Close with the Key Takeaways slide and point students to the next part.",
        )

    def objectives_slide(self, sections):
        s = self._slide()
        self._top_bar(s)
        self._title(s, "What You Will Learn")
        body = s.shapes.add_textbox(Inches(0.8), Inches(1.5), Inches(11.7), Inches(5.3))
        tf = body.text_frame
        tf.word_wrap = True
        first = True
        for sec in sections:
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            first = False
            p.space_after = Pt(10)
            r = p.add_run()
            r.text = "▸  " + sec["heading"]
            r.font.name = FONT
            r.font.size = Pt(22)
            r.font.color.rgb = PRIMARY
            r.font.bold = True
        agenda = "\n".join(f"• {sec['heading']}" for sec in sections)
        self._notes(s, "Agenda — set expectations at the start of the lecture:\n\n" + agenda)
        self._footer(s)

    def _title(self, slide, text, size=30):
        tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12.1), Inches(0.95))
        p = tb.text_frame.paragraphs[0]
        r = p.add_run()
        r.text = text
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = True
        r.font.color.rgb = PRIMARY

    def section_slide(self, heading, bullets, explanation=None, notes=None):
        s = self._slide()
        self._top_bar(s)
        self._title(s, heading, size=28)

        top = 1.35
        if explanation:
            tb = s.shapes.add_textbox(Inches(0.8), Inches(1.35), Inches(11.7), Inches(1.15))
            tf = tb.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            r = p.add_run()
            r.text = explanation
            r.font.name = FONT
            r.font.size = Pt(17)
            r.font.italic = True
            r.font.color.rgb = ACCENT
            top = 2.55

        body = s.shapes.add_textbox(Inches(0.8), Inches(top), Inches(11.7), Inches(6.0 - top))
        tf = body.text_frame
        tf.word_wrap = True
        first = True
        for term, definition in bullets:
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            first = False
            p.space_after = Pt(8)
            r1 = p.add_run()
            r1.text = "•  " + term
            r1.font.name = FONT
            r1.font.size = Pt(19)
            r1.font.bold = True
            r1.font.color.rgb = PRIMARY
            r2 = p.add_run()
            r2.text = " — " + definition
            r2.font.name = FONT
            r2.font.size = Pt(19)
            r2.font.color.rgb = DARK
        if notes is None:
            lines = [f"• {t}: {d}" if d else f"• {t}" for t, d in bullets]
            notes = ("Talking points:\n\n" + "\n".join(lines)) if lines else ""
        self._notes(s, notes)
        self._footer(s)

    def keyidea_slide(self, heading, text, notes=None):
        """A section that has only a plain explanation gets a single
        prominent 'Key Idea' slide."""
        s = self._slide()
        self._top_bar(s)
        self._title(s, heading, size=28)
        tb = s.shapes.add_textbox(Inches(0.9), Inches(2.3), Inches(11.5), Inches(2.8))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        r = p.add_run()
        r.text = text
        r.font.name = FONT
        r.font.size = Pt(24)
        r.font.italic = True
        r.font.color.rgb = PRIMARY
        self._notes(s, notes if notes is not None else text)
        self._footer(s)

    def table_slide(self, heading, table, notes=None):
        s = self._slide()
        self._top_bar(s)
        self._title(s, heading + " — Key Concepts", size=26)

        rows, cols = len(table), len(table[0])
        left, top = Inches(0.8), Inches(1.5)
        width = Inches(11.7)
        height = Inches(0.5 * rows + 0.2)

        shape = s.shapes.add_table(rows, cols, left, top, width, height)
        tbl = shape.table
        tbl.columns[0].width = Inches(2.4)
        for c in range(1, cols):
            tbl.columns[c].width = Inches((11.7 - 2.4) / (cols - 1))

        for r in range(rows):
            for c in range(cols):
                cell = tbl.cell(r, c)
                text = truncate(table[r][c], 60) if c > 0 else truncate(table[r][c], 34)
                cell.text = text
                para = cell.text_frame.paragraphs[0]
                run = para.runs[0] if para.runs else para.add_run()
                run.font.name = FONT
                run.font.size = Pt(14 if r > 0 else 15)
                run.font.bold = (r == 0)
                run.font.color.rgb = WHITE if r == 0 else DARK
                cell.fill.solid()
                cell.fill.fore_color.rgb = PRIMARY if r == 0 else (LIGHT if r % 2 == 0 else WHITE)
        if notes is None:
            notes = "\n".join(" | ".join(row) for row in table)
        self._notes(s, notes)
        self._footer(s)

    def part_divider(self, part_title, n_ex):
        """Transition slide before a part's exercise set (Part 9 deck)."""
        s = self._slide()
        self._top_bar(s)

        tb = s.shapes.add_textbox(Inches(0.9), Inches(2.4), Inches(11.5), Inches(0.8))
        p = tb.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = "Exercise Set"
        r.font.name = FONT
        r.font.size = Pt(20)
        r.font.bold = True
        r.font.color.rgb = ACCENT

        tb = s.shapes.add_textbox(Inches(0.9), Inches(3.2), Inches(11.5), Inches(1.6))
        p = tb.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = part_title
        r.font.name = FONT
        r.font.size = Pt(36)
        r.font.bold = True
        r.font.color.rgb = PRIMARY

        self._notes(s, f"Transition — move to the exercises for {part_title} "
                       f"({n_ex} activities). Have students work individually or in pairs.")
        self._footer(s)

    def activity_slide(self, part_title, ex, sol):
        """One classroom-activity slide per exercise: prompt on screen, the
        full solution (text + code) in the speaker notes for the instructor."""
        s = self._slide()
        self._top_bar(s)
        num = ex["num"]
        etype = ex["type"]
        prompt = ex["prompt"]
        code = ex["code"]

        # title + part label
        tb = s.shapes.add_textbox(Inches(0.6), Inches(0.32), Inches(9.8), Inches(0.9))
        p = tb.text_frame.paragraphs[0]
        r = p.add_run()
        r.text = f"Activity {num}"
        r.font.name = FONT
        r.font.size = Pt(30)
        r.font.bold = True
        r.font.color.rgb = PRIMARY

        tb = s.shapes.add_textbox(Inches(0.62), Inches(1.1), Inches(9.8), Inches(0.45))
        p = tb.text_frame.paragraphs[0]
        r = p.add_run()
        r.text = part_title
        r.font.name = FONT
        r.font.size = Pt(15)
        r.font.color.rgb = GREY

        # type badge
        chip = s.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE, Inches(10.55), Inches(0.42), Inches(2.15), Inches(0.6))
        chip.fill.solid()
        chip.fill.fore_color.rgb = TYPE_COLORS.get(etype, ACCENT)
        chip.line.fill.background()
        chip.text_frame.word_wrap = True
        p = chip.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = etype
        r.font.name = FONT
        r.font.size = Pt(16)
        r.font.bold = True
        r.font.color.rgb = WHITE

        # prompt
        tb = s.shapes.add_textbox(Inches(0.8), Inches(1.85), Inches(11.7), Inches(2.95))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        r = p.add_run()
        r.text = prompt
        r.font.name = FONT
        r.font.size = Pt(21)
        r.font.color.rgb = DARK

        # code given with the prompt (e.g. the data in exercise 1.3)
        if code:
            lines = code.splitlines()
            shown = "\n".join(lines[:9])
            if len(lines) > 9:
                shown += "\n…"
            tb = s.shapes.add_textbox(Inches(0.8), Inches(4.9), Inches(11.7), Inches(1.55))
            tb.fill.solid()
            tb.fill.fore_color.rgb = LIGHT
            tf = tb.text_frame
            tf.word_wrap = False
            p = tf.paragraphs[0]
            r = p.add_run()
            r.text = shown
            r.font.name = "Consolas"
            r.font.size = Pt(13)
            r.font.color.rgb = DARK

        # hint that the solution lives in the notes
        tb = s.shapes.add_textbox(Inches(0.8), Inches(6.55), Inches(11.7), Inches(0.4))
        p = tb.text_frame.paragraphs[0]
        r = p.add_run()
        r.text = "Solution: see the speaker notes (Presenter View)"
        r.font.name = FONT
        r.font.size = Pt(12)
        r.font.italic = True
        r.font.color.rgb = GREY

        notes = (f"Classroom activity — have students attempt this BEFORE revealing the solution.\n\n"
                 f"Exercise {num} [{etype}] — {part_title}\n\n"
                 f"Prompt: {prompt}\n")
        if code:
            notes += f"\nCode given with the prompt:\n{code}\n"
        if sol:
            notes += f"\n--- SOLUTION ---\n{sol['text']}\n"
            if sol["code"]:
                notes += f"\n{sol['code']}\n"
        else:
            notes += "\n--- SOLUTION ---\n(not provided in the notes file)"
        self._notes(s, notes)
        self._footer(s)

    def summary_slide(self, sections, next_part=None):
        s = self._slide()
        self._top_bar(s)
        self._title(s, "Key Takeaways")
        body = s.shapes.add_textbox(Inches(0.8), Inches(1.5), Inches(11.7), Inches(5.0))
        tf = body.text_frame
        tf.word_wrap = True
        first = True
        for sec in sections:
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            first = False
            p.space_after = Pt(8)
            r = p.add_run()
            r.text = "✓  " + sec["heading"]
            r.font.name = FONT
            r.font.size = Pt(20)
            r.font.color.rgb = DARK
        recap = "\n".join(f"✓ {sec['heading']}" for sec in sections)
        self._notes(s, "Recap — review each point and invite questions before moving on:\n\n" + recap)
        if next_part:
            tb = s.shapes.add_textbox(Inches(0.8), Inches(6.2), Inches(11.7), Inches(0.6))
            p = tb.text_frame.paragraphs[0]
            r = p.add_run()
            r.text = f"Next → {next_part}"
            r.font.name = FONT
            r.font.size = Pt(18)
            r.font.bold = True
            r.font.color.rgb = ACCENT
        self._footer(s)

    def save(self, path):
        self.prs.save(path)


# ----------------------------------------------------------------------------
# Deck assembly per part
# ----------------------------------------------------------------------------
def build_deck(part_num, path, next_title=None):
    title, sections = parse_part(path)
    subtitle = "Classroom Lecture Slides — Data Science Notes"

    deck = Deck(part_num, title, subtitle)
    deck.title_slide()
    deck.objectives_slide(sections)

    generic = {"simple explanation", "simple example", "expert example",
               "key concepts", "summary", "simple definition"}

    for sec in sections:
        heading = sec["heading"]
        full_text = section_full_text(sec["items"])
        explanation = first_text(sec["items"], "Simple Explanation")
        terms = terms_of(sec["items"])

        # drop self-referential terms (term == the section heading,
        # ignoring the leading "NN. " number)
        hname = re.sub(r"^\d+\.\s*", "", heading).lower()
        terms = [(t, d) for t, d in terms
                 if re.sub(r"^\d+\.\s*", "", t).lower() != hname]

        # enrich with plain bullets or per-subheading explanations if needed
        if len(terms) < 2:
            extra = bullets_of(sec["items"], "Simple Example", n=4)
            for e in extra:
                terms.append((e.split(":")[0][:28] if ":" in e else e[:28], e))
        if len(terms) < 2:
            terms = subsection_terms(sec["items"])

        if terms:
            deck.section_slide(heading, terms[:7], explanation, notes=full_text)
        elif explanation:
            deck.keyidea_slide(heading, explanation, notes=full_text)
        else:
            # bare subsection names, but skip ones that are just table titles
            subs = []
            items = sec["items"]
            for i, (k, v) in enumerate(items):
                nxt = items[i + 1] if i + 1 < len(items) else None
                if (k == "sub" and v.lower() not in generic
                        and not (nxt and nxt[0] == "table")):
                    subs.append(v)
            if subs:
                deck.section_slide(heading, [(s, "") for s in subs[:7]], notes=full_text)

        for table in tables_of(sec["items"]):
            deck.table_slide(heading, table, notes=full_text)

    deck.summary_slide(sections, next_title)
    return deck


def build_exercise_deck(path):
    """Part 9 becomes a classroom-activity deck: one slide per exercise with
    the prompt on screen and the full solution in the speaker notes."""
    title, _ = parse_part(path)
    parts = parse_exercises(path)

    deck = Deck(9, title, "Classroom Activity Deck — Data Science Notes")
    deck.title_slide()
    deck.section_slide("How to Run This Session", [
        ("Conceptual", "Explain in plain words — practice the course vocabulary."),
        ("Coding", "Write and run real code; verify the output yourself."),
        ("Challenge", "Expert level — combine multiple skills and expect to think."),
        ("Attempt first", "Work every exercise BEFORE reading its solution."),
        ("Solutions in the notes", "Each activity's solution is in the speaker notes — reveal it after the class has tried."),
        ("Answer Bank Tips", "Review the tips slide before starting the session."),
    ])

    for part in parts:
        if part["title"] == "Answer Bank Tips":
            deck.section_slide("Answer Bank Tips", part["tips"])
            continue
        deck.part_divider(part["title"], len(part["exercises"]))
        for ex in part["exercises"]:
            deck.activity_slide(part["title"], ex, part["solutions"].get(ex["num"]))

    recap = [{"heading": p["title"]} for p in parts if p["title"] != "Answer Bank Tips"]
    deck.summary_slide(recap)
    return deck


def main():
    import os
    parts = []
    for i in range(1, 10):
        matches = glob.glob(f"Part {i} - *.md")
        if matches:
            parts.append((i, matches[0]))
    parts.sort()

    out_dir = "slides"
    os.makedirs(out_dir, exist_ok=True)

    for idx, (num, path) in enumerate(parts):
        next_title = parts[idx + 1][1].replace(".md", "") if idx + 1 < len(parts) else None
        if num == 9:
            deck = build_exercise_deck(path)
        else:
            deck = build_deck(num, path, next_title)
        out = os.path.join(out_dir, os.path.basename(path).replace(".md", ".pptx"))
        deck.save(out)
        print(f"Generated: {out}  ({deck.n} slides)")


if __name__ == "__main__":
    main()
