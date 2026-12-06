#1. read every .py and .ipynb in this project
#2. check them against the rules in my STYLE.md(section 2,3,5 and 8)
#3. print whatever breaks a rule,with the file and the line,so i can go and fix it
#run this before showing the project to anybody.it catches the things that make code
#look like it was generated:type hints everywhere,Args:/Returns: docstrings,logging,
#classes for no reason,and comments written as neat capitalised sentences
import re
import json
import glob


# -------------------- Setup --------------------
#these follow my teacher's genai course style instead,where spaces around = inside a call
#are normal and 4 space indent is the rule.everything else still applies to them
GENAI_FILES = ["main.py", "create_database.py"]

SKIP = [".venv", "chroma_db", "__pycache__"]

#a comment is allowed a space after the # if it is a section divider or a numbered step
COMMENT_ALLOWED = re.compile(r"^#\s*(-{3,}|\d+\.|!!)")

#"x = 1" with spaces,but not "==" ">=" "+=" and not a keyword argument inside a call
SPACED_ASSIGN = re.compile(r"^\s*[A-Za-z_][\w\.\[\]'\"]*\s+=\s+[^=]")

TYPE_HINT = re.compile(r"def\s+\w+\s*\([^)]*:\s*\w|->\s*[\w\[\]]+\s*:")
DOCSTRING_SECTION = re.compile(r"\b(Args|Arguments|Returns|Raises|Parameters|Yields)\s*:")


def code_lines(path):
    """Give back (line number,text) for the code in a .py or the code cells of a notebook"""
    if path.endswith(".py"):
        return list(enumerate(open(path).read().split("\n"), 1))

    nb = json.load(open(path))
    out = []
    n = 0
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        for line in "".join(cell["source"]).split("\n"):
            n += 1
            out.append((n, line))
    return out


# -------------------- The rules --------------------
def check(path, lines):
    """Everything that breaks a rule in one file"""
    problems = []
    is_notebook = path.endswith(".ipynb")
    is_genai = any(path.endswith(f) for f in GENAI_FILES)
    text = "\n".join(l for _, l in lines)

    #pydantic models are the one place a class is allowed,so find them first and let them off
    pydantic_lines = set()
    for i, line in lines:
        if re.match(r"\s*class\s+\w+\s*\(\s*BaseModel\s*\)", line):
            pydantic_lines.add(i)

    for i, line in lines:
        stripped = line.strip()

        #section 5:things i never write
        if stripped.startswith("if __name__"):
            problems.append((i, 'if __name__ == "__main__" - i do not write this'))
        if stripped.startswith("from __future__"):
            problems.append((i, "from __future__ import - not mine"))
        if stripped.startswith("import logging") or stripped.startswith("from logging"):
            problems.append((i, "logging - i use print()"))
        if re.match(r"\s*from typing import", line) and not is_genai:
            problems.append((i, "typing import outside the genai files"))

        #a class is only allowed if it is a pydantic model
        if re.match(r"\s*class\s+\w+", line) and i not in pydantic_lines:
            problems.append((i, "a class that is not a pydantic model"))

        #type hints in a def
        if TYPE_HINT.search(line) and "BaseModel" not in line:
            problems.append((i, "type hints in a def"))

        #comments written as a neat capitalised sentence
        if stripped.startswith("# ") and not COMMENT_ALLOWED.match(stripped):
            body = stripped[2:].strip()
            words = body.split()
            #"OR should NOT match" is mine,i shout a word when i want to stress it.
            #the generated kind is a tidy sentence:one capital at the front,rest lowercase
            shouted = any(w.isupper() and len(w) > 1 for w in words)
            if len(words) > 2 and body[:1].isupper() and body[1:2].islower() and not shouted:
                problems.append((i, f'comment reads like a sentence: "{body[:44]}"'))

        #section 2:no spaces around = in my notebooks
        if is_notebook and SPACED_ASSIGN.match(line) and "(" not in line.split("=")[0]:
            problems.append((i, f"spaces around = : {stripped[:44]}"))

    #docstrings that run on,or have Args:/Returns: in them.only the string directly under
    #a def counts:my streamlit files keep html in triple quotes and that is not a docstring
    for doc in re.findall(r'(?:def|class)\s+\w+[^\n:]*:\s*\n\s*"""(.*?)"""', text, re.S):
        if DOCSTRING_SECTION.search(doc):
            problems.append((0, "docstring with Args:/Returns: sections"))
        elif doc.strip().count("\n") > 0:
            problems.append((0, f'docstring over one line: "{doc.strip()[:40]}"'))

    return problems


# -------------------- Run it --------------------
files = []
for pattern in ["*.py", "*.ipynb", "notebooks/*.ipynb"]:
    for f in sorted(glob.glob(pattern)):
        if not any(s in f for s in SKIP) and not f.endswith("check_style.py") and f not in files:
            files.append(f)

total = 0
for path in files:
    problems = check(path, code_lines(path))
    total += len(problems)
    mark = "ok" if not problems else f"{len(problems)} problems"
    print(f"{path:<42}{mark}")
    for i, message in problems[:12]:
        where = f"line {i}" if i else "      "
        print(f"    {where:<10}{message}")

print("-"*70)
if total:
    print(f"{total} things to fix before this looks like my code")
else:
    print("nothing flagged,this reads like my own code")
