"""Plain Markdown summary of a structured assessment."""

def render_markdown(report: dict) -> str:
    # JSON inputs can contain markup. Escape HTML and Markdown control characters.
    def safe(value: object) -> str:
        import html
        import re
        escaped = html.escape(str(value), quote=True)
        return re.sub(r"([\\`*_{}\[\]()#+.!|>~-])", r"\\\1", escaped)

    lines = ["# Fault proxy assessment", "", f"Run: {safe(report['run_id'])}",
             f"Overall verdict: **{safe(report['overall'])}**", f"Evidence origin: {safe(report['origin'])}", ""]
    for case in report["cases"]:
        lines += [f"## {safe(case['id'])} ({safe(case['mode'])})", "",
                  f"Verdict: **{safe(case['verdict'])}**", "",
                  f"Exposure: {safe(case['exposure'])}", ""]
        lines += [f"- {safe(reason)}" for reason in case["reasons"]]
        lines.append("")
    lines += ["## Limitations", ""] + [f"- {safe(item)}" for item in report["limitations"]]
    return "\n".join(lines) + "\n"
