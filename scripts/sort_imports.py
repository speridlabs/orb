import sys

from pathlib import Path

ROOTS = ("orb", "tests", "examples", "evals/helpers", "scripts")


def main(check: bool) -> None:
    changed = [path for root in ROOTS for path in Path(root).rglob("*.py") if reformat(path, write=not check)]
    if changed:
        print("\n".join(str(p) for p in changed))
        if check: sys.exit(1)


def reformat(path: Path, write: bool) -> bool:
    lines = path.read_text().splitlines()
    start, end = import_span(lines)
    if start is None: return False
    block = logical_lines(lines[start:end])
    future = sorted({line for line in block if line.startswith("from __future__")})
    plain = sorted((line for line in block if line.startswith("import ")), key=length_key)
    external = [line for line in block if line.startswith("from ") and not is_local(line) and line not in future]
    local_groups = group_local([line for line in block if is_local(line)])
    groups: list[list[str]] = [g for g in [future, plain, sorted(external, key=length_key), *local_groups] if g]
    formatted = "\n\n".join("\n".join(g) for g in groups).splitlines()
    if formatted == lines[start:end]: return False
    if write: path.write_text("\n".join(lines[:start] + formatted + lines[end:]) + "\n")
    return True


def import_span(lines: list[str]) -> tuple[int | None, int]:
    start = next((i for i, line in enumerate(lines) if is_import(line)), None)
    if start is None: return None, 0
    end, depth = start, 0
    while end < len(lines) and (depth > 0 or is_import(lines[end]) or not lines[end].strip()):
        depth += lines[end].count("(") - lines[end].count(")")
        end += 1
    while end > start and not lines[end - 1].strip(): end -= 1
    return start, end


def logical_lines(raw: list[str]) -> list[str]:
    out: list[str] = []
    for line in raw:
        if not line.strip(): continue
        if out and (out[-1].count("(") > out[-1].count(")")): out[-1] += "\n" + line
        else: out.append(line)
    return out


def is_import(line: str) -> bool:
    return (line.startswith("import ") or line.startswith("from ")) and " import " in line + " import "


def is_local(line: str) -> bool:
    return line.startswith("from orb") or line.startswith("from evals") or line.startswith("from tests")


def group_local(lines: list[str]) -> list[list[str]]:
    groups: dict[str, list[str]] = {}
    for line in lines:
        module = line.split()[1]
        groups.setdefault(".".join(module.split(".")[:2]), []).append(line)
    return [sorted(groups[key], key=length_key) for key in sorted(groups)]


def length_key(line: str) -> tuple[int, str]:
    first = line.splitlines()[0]
    return (len(first) + 1000 * ("\n" in line), first)


if __name__ == "__main__":
    main(check="--check" in sys.argv)
