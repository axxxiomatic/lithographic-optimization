"""Удаление ссылок на пункты бэклога из исходников (.py).

Вырезает токены вида «B-12» / «E-05» в комментариях, докстроках и
строковых литералах; идентификаторы проверок вида L3.1j не затрагиваются
(шаблон требует префикс B или E и дефис).

    python tools/strip_backlog_refs.py src tests tools          # отчёт
    python tools/strip_backlog_refs.py src --write              # правка на месте
    python tools/strip_backlog_refs.py src --check              # только код возврата
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

TOKEN = r"[BE]-\d{2}"
_PAREN = re.compile(r"\s*[\(\[]\s*" + TOKEN + r"\s*[\)\]]")
_COLON = re.compile(TOKEN + r"\s*[:：]\s*")
_TOKEN_RE = re.compile(r"\s*" + TOKEN + r"\b")
_PUNCT = re.compile(r"\s+([,.;:!?])")
_TRAIL_DASH = re.compile(r"\s+[—–-]\s*$")


def _clean_line(line: str) -> str:
    head = line[:len(line) - len(line.lstrip())]
    body = line.lstrip()
    body = _PUNCT.sub(r"\1", body)
    body = _TRAIL_DASH.sub("", body)
    return head + body.rstrip() if body.strip() else head.rstrip()


def strip_text(text: str) -> tuple:
    """Возвращает (новый текст, число удалённых ссылок)."""
    count = 0

    def sub(pat, s):
        nonlocal count
        s, n = pat.subn("", s)
        count += n
        return s

    out_lines = []
    for line in text.splitlines():
        new = _PAREN.sub("", line)
        n1 = count
        new, n2 = _COLON.subn("", new)
        count = n1 + n2
        before = count
        new = _TOKEN_RE.sub("", new)
        count = before + len(_TOKEN_RE.findall(
            _PAREN.sub("", _COLON.sub("", line))))
        out_lines.append(new)
    cleaned = "\n".join(_clean_line(ln) for ln in out_lines)
    if text.endswith("\n"):
        cleaned += "\n"
    return cleaned, count


def iter_py_files(roots) -> list:
    files = []
    for r in roots:
        r = Path(r)
        if r.is_file():
            if r.suffix == ".py":
                files.append(r)
        else:
            files += sorted(r.rglob("*.py"))
    return files


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description="Удаление ссылок на пункты бэклога из .py файлов")
    p.add_argument("paths", nargs="+", type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--write", action="store_true", help="писать на месте")
    g.add_argument("--check", action="store_true",
                   help="код 1, если где-то есть ссылки")
    a = p.parse_args(argv)
    dirty = 0
    for f in iter_py_files(a.paths):
        text = f.read_text(encoding="utf-8")
        new, n = strip_text(text)
        if n:
            dirty += 1
            print(f"{f}: {n} ссылок")
            if a.write:
                f.write_text(new, encoding="utf-8")
    if dirty and not a.write:
        print(f"файлов со ссылками: {dirty} (перезапуск с --write исправит)",
              file=sys.stderr)
    return 1 if (dirty and not a.write) else 0


if __name__ == "__main__":
    raise SystemExit(main())