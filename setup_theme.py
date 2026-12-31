import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAGES = ROOT / "pages"

THEME_CODE = """from assets.theme import apply_theme
apply_theme()
"""


def setup_file(file_path):
    source = file_path.read_text(encoding="utf-8")

    # Prevent duplicate theme installation
    if "apply_theme()" in source:
        print(f"Already configured: {file_path.name}")
        return

    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        print(f"Syntax error in {file_path.name}: {error}")
        return

    # Find Streamlit page configuration
    config_calls = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "set_page_config"
            ):
                config_calls.append(node)

    if not config_calls:
        print(f"Page configuration missing: {file_path.name}")
        return

    config = min(config_calls, key=lambda node: node.lineno)
    lines = source.splitlines(keepends=True)

    indentation = " " * config.col_offset

    insertion = (
        f"\n{indentation}from assets.theme import apply_theme\n"
        f"{indentation}apply_theme()\n"
    )

    lines.insert(config.end_lineno, insertion)

    file_path.write_text("".join(lines), encoding="utf-8")

    print(f"Theme applied: {file_path.name}")


def main():
    files = [ROOT / "app.py"]

    if PAGES.exists():
        files.extend(PAGES.rglob("*.py"))

    print("\nFraudLens Theme Configuration\n")

    for file_path in files:
        if file_path.exists():
            setup_file(file_path)

    print("\nConfiguration complete.")


if __name__ == "__main__":
    main()