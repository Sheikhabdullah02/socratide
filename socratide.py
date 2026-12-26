"""Socratide: a small, transparent tutor for introductory Python course notes.

Pipeline: Markdown notes -> chunks (with topic metadata and code) -> BM25 keyword
retrieval -> a hint (levels 1-3) or a direct answer, with citations, solution-request
detection, a code-leak classifier and abstention when the notes do not support an answer.

Standard library only. BM25 is keyword matching, not semantic understanding, and its
scores are not probabilities of correctness.

Usage (see README.md):
    python socratide.py                 # demo
    python socratide.py test            # built-in regression tests
    python socratide.py ask "What is a for loop?" --mode hint --level 2
    python socratide.py chat            # interactive
    python socratide.py ingest --docs notes_dir --out chunks.jsonl
    python socratide.py eval            # retrieval and abstention metrics
"""
from __future__ import annotations

import argparse
import ast
import difflib
import http.server
import json
import math
import os
import re
import sys
import tempfile
import textwrap
import unittest
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

# ---------------------------------------------------------------------------
# Original sample course material (preserved unchanged)
# ---------------------------------------------------------------------------

SAMPLE_MATERIAL = {
    "python_loops": """
# Python Loops (Sample Course Notes)

## For Loops
A for loop repeats a block of code once for each item in a sequence such as a list or a range. Use range to repeat something a fixed number of times. The loop variable takes each value in turn.

```python
for number in range(3):
    print(number)
```

## While Loops
A while loop repeats its block as long as a condition stays true. Make sure something inside the loop changes the condition, otherwise the loop never ends.

```python
count = 0
while count < 3:
    count += 1
```
""",
    "python_functions": """
# Python Functions (Sample Course Notes)

## Defining Functions
A function is a named block of code defined with the def keyword. Parameters are the names listed in brackets after the function name. The return keyword sends a value back to the caller.

```python
def add(a, b):
    return a + b
```

## Calling Functions
To run a function, write its name followed by brackets containing the arguments. The value that the function returns can be stored in a variable.

```python
total = add(2, 3)
print(total)
```
""",
    "python_collections": """
# Python Lists and Dictionaries (Sample Course Notes)

## Lists
A list stores an ordered collection of items inside square brackets. Use append to add an item to the end of a list. Indexes start at zero, so the first item is at index 0.

```python
fruits = ["apple", "pear"]
fruits.append("plum")
print(fruits[0])
```

## Dictionaries
A dictionary stores key and value pairs inside curly brackets. Use the key to look up its value.

```python
ages = {"Sam": 20, "Lee": 22}
print(ages["Sam"])
```
""",
    "python_errors": """
# Python Errors and Debugging (Sample Course Notes)

## Common Errors
A SyntaxError means Python cannot understand the code, often because of a missing colon or bracket. An IndentationError means a block is not indented consistently. A NameError means a variable is used before it has been defined.

## Debugging Steps
Read the error message starting from the last line, because it names the error and the line number. Use print to check the value of variables while the program runs. Change one thing at a time and run the program again.
""",
}

# Additional course notes, written for this project in the same style as SAMPLE_MATERIAL.
# SAMPLE_MATERIAL stays the original four documents; ingest_course() uses both.
EXTENDED_MATERIAL = {
    "python_basics": """
# Python Basics (Course Notes)

## Variables
A variable is a name that refers to a value. Create one by writing the name, an equals sign and the value. Names are case sensitive, so score and Score are different variables.

```python
score = 10
name = "Sam"
```

## Data Types
Every value has a type. An int is a whole number, a float has a decimal point, a str is text inside quotes and a bool is either True or False. Use the type function to check the type of a value.

```python
print(type(3))
print(type(3.5))
print(type("hi"))
```

## Input and Output
Use print to show a value on the screen. Use input to ask the user to type something. The input function always returns a string, so convert it with int or float if you need a number.

```python
age = int(input("Age? "))
print("Next year you will be", age + 1)
```

## Operators
Arithmetic operators are plus, minus, star for multiplication, slash for division, double slash for whole number division, percent for the remainder and double star for powers. Comparison operators such as double equals, not equals, less than and greater than give True or False.
""",
    "python_conditionals": """
# Python Conditionals (Course Notes)

## If Statements
An if statement runs a block of code only when its condition is true. The condition ends with a colon and the block must be indented.

```python
temperature = 30
if temperature > 25:
    print("hot")
```

## Else and Elif
Use else to run code when the condition is false. Use elif to test another condition when the earlier ones were false. Python checks the conditions from top to bottom and runs only the first block that matches.

```python
if mark >= 70:
    grade = "A"
elif mark >= 50:
    grade = "B"
else:
    grade = "C"
```

## Boolean Logic
Combine conditions with and, or and not. The and operator needs both sides true, the or operator needs at least one side true and the not operator flips True and False.
""",
    "python_strings": """
# Python Strings (Course Notes)

## Working With Strings
A string is a sequence of characters inside single or double quotes. Use len to count the characters. Strings are indexed like lists, so the first character is at index 0. Strings cannot be changed after they are created, so methods return a new string.

```python
word = "python"
print(len(word))
print(word[0])
print(word.upper())
```

## String Formatting
An f-string puts values inside text. Write the letter f before the opening quote and put variable names inside curly brackets. Use plus to join strings together, which is called concatenation.

```python
name = "Sam"
print(f"Hello {name}")
```

## Slicing
A slice takes part of a string or list. Write the start index and the stop index inside square brackets separated by a colon. The stop index is not included.

```python
word = "python"
print(word[0:3])
```
""",
    "python_more_collections": """
# Python Tuples and Sets (Course Notes)

## Tuples
A tuple is an ordered collection like a list, but it cannot be changed after it is created. Write a tuple inside round brackets. Use a tuple for values that should stay fixed, such as coordinates.

```python
point = (3, 4)
print(point[0])
```

## Sets
A set stores unique items with no duplicates and no order. Write a set inside curly brackets. Use add to put an item in a set. Sets are useful for removing duplicates and for checking membership quickly.

```python
colours = {"red", "blue", "red"}
colours.add("green")
print(len(colours))
```

## Looping Over Collections
Loop over a list directly to get each item. Loop over a dictionary with items to get each key and value together. Use enumerate when you need the index as well as the item.

```python
for key, value in ages.items():
    print(key, value)
```
""",
    "python_files": """
# Python Files (Course Notes)

## Reading Files
Use open to read a file and the with statement to close it automatically. The read method returns the whole file as one string. Looping over the file gives one line at a time.

```python
with open("notes.txt") as f:
    for line in f:
        print(line.strip())
```

## Writing Files
Open a file with the mode w to write to it. Writing with mode w replaces the existing contents. Use mode a to add to the end instead.

```python
with open("out.txt", "w") as f:
    f.write("hello")
```
""",
    "python_exceptions": """
# Python Exceptions (Course Notes)

## Try and Except
An exception is an error that happens while the program runs. Put risky code in a try block and handle the error in an except block, so the program does not crash. Name the error type you expect, such as ValueError or ZeroDivisionError.

```python
try:
    number = int("abc")
except ValueError:
    print("not a number")
```

## Common Runtime Errors
A TypeError means an operation was used on the wrong type of value. A ValueError means the type is right but the value is not. An IndexError means a list index is outside the list. A KeyError means a dictionary key does not exist. A ZeroDivisionError means a number was divided by zero.
""",
    "python_modules": """
# Python Modules and Classes (Course Notes)

## Modules
A module is a file of Python code that you can reuse. Use the import statement to load a module, then write the module name, a dot and the name of what you want. The math module has functions such as sqrt, and the random module can pick random numbers.

```python
import math
print(math.sqrt(16))
```

## Classes
A class is a blueprint for creating objects. The init method runs when an object is created and sets up its attributes. The first parameter of every method is self, which refers to the object itself.

```python
class Dog:
    def __init__(self, name):
        self.name = name

    def speak(self):
        return self.name + " says woof"
```
""",
}

# ---------------------------------------------------------------------------
# Limits and constants
# ---------------------------------------------------------------------------

HEADING_RE = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)[ \t]*$")
FENCE = "```"  # kept for compatibility; the parser also accepts ~~~ and longer fences
FENCE_OPEN_RE = re.compile(r"^( {0,3})(`{3,}|~{3,})(.*)$")
DEFAULT_MAX_CHARS = 600
MIN_MAX_CHARS = 20
MAX_DOC_CHARS = 2_000_000      # refuse absurdly large documents instead of exhausting memory
MAX_QUESTION_CHARS = 2_000
MAX_HINT_LEVEL = 3
MODES = ("hint", "direct")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Chunk:
    """One retrievable piece of course material: a section's prose plus its code."""
    chunk_id: str
    doc_name: str
    topic: str
    text: str
    code: str = ""

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if not isinstance(value, str):
                raise TypeError(f"Chunk.{f.name} must be str, got {type(value).__name__}")
        for name in ("chunk_id", "doc_name", "topic"):
            if not getattr(self, name).strip():
                raise ValueError(f"Chunk.{name} must not be empty")
        if not self.text.strip() and not self.code.strip():
            raise ValueError(f"Chunk {self.chunk_id!r} has neither text nor code")

    def citation(self) -> str:
        return f"{self.doc_name} > {self.topic}"

    def searchable(self) -> str:
        return f"{self.topic} {self.text} {self.code}"

    @classmethod
    def from_dict(cls, record: object) -> "Chunk":
        if not isinstance(record, dict):
            raise ValueError(f"record must be a JSON object, got {type(record).__name__}")
        allowed = {f.name for f in fields(cls)}
        required = allowed - {"code"}
        missing = required - record.keys()
        extra = record.keys() - allowed
        if missing:
            raise ValueError(f"missing field(s): {', '.join(sorted(missing))}")
        if extra:
            raise ValueError(f"unknown field(s): {', '.join(sorted(extra))}")
        return cls(**record)


@dataclass
class TutorReply:
    """What the tutor said and metadata describing it.

    leaked: True whenever the reply exposes executable Python code (fenced or not),
        including intentional course examples. It is never False when code is shown.
    code_class: finer classification of that code, see classify_code().
    """
    text: str
    citations: list[str] = field(default_factory=list)
    abstained: bool = False
    mode: str = "hint"
    level: int = 1
    solution_request: bool = False
    leaked: bool = False
    request_type: str = "conceptual"
    code_class: str = "none"

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.abstained and self.citations:
            raise ValueError("an abstained reply cannot carry citations")
        if self.leaked != (self.code_class != "none"):
            raise ValueError("leaked must be True exactly when code_class is not 'none'")


# ---------------------------------------------------------------------------
# Markdown ingestion
# ---------------------------------------------------------------------------

def _fence_open(line: str) -> tuple[str, int, int] | None:
    """Return (fence_char, fence_len, indent) if line opens a fenced code block."""
    m = FENCE_OPEN_RE.match(line)
    if not m:
        return None
    fence, info = m.group(2), m.group(3)
    if fence[0] == "`" and "`" in info:  # CommonMark: backtick info strings cannot contain backticks
        return None
    return fence[0], len(fence), len(m.group(1))


def _fence_closes(line: str, char: str, length: int) -> bool:
    stripped = line.strip()
    return (len(line) - len(line.lstrip(" ")) <= 3 and len(stripped) >= length
            and set(stripped) == {char})


def split_blocks(section_lines: list[str]) -> list[tuple[str, str]]:
    """Split a section's lines into ("text", paragraph) and ("code", code) blocks.

    Paragraph lines keep their line breaks (Markdown formatting is preserved).
    Code keeps exact indentation and inner blank lines. An unclosed fence runs to the
    end of the section (CommonMark behaviour) instead of being dropped.
    """
    blocks: list[tuple[str, str]] = []
    paragraph: list[str] = []
    code: list[str] = []
    fence: tuple[str, int, int] | None = None

    def flush_paragraph() -> None:
        if paragraph:
            blocks.append(("text", "\n".join(paragraph)))
            paragraph.clear()

    def flush_code() -> None:
        body = "\n".join(code).strip("\n")
        if body.strip():
            blocks.append(("code", body))
        code.clear()

    for line in section_lines:
        if fence is not None:
            if _fence_closes(line, fence[0], fence[1]):
                flush_code()
                fence = None
            else:
                indent = min(fence[2], len(line) - len(line.lstrip(" ")))
                code.append(line[indent:].rstrip())
            continue
        opened = _fence_open(line)
        if opened:
            flush_paragraph()
            fence = opened
        elif line.strip():
            paragraph.append(line.rstrip())
        else:
            flush_paragraph()
    flush_paragraph()
    if fence is not None:
        flush_code()
    return blocks


def _split_sections(text: str, doc_name: str) -> list[tuple[str, list[str]]]:
    """Split a document into (topic, lines) sections, ignoring headings inside fences.

    H1 is the document title. Topics for H2+ are heading paths such as "Loops > Range".
    Text before the first H2 belongs to the H1 title (or to doc_name if there is no H1).
    """
    sections: list[tuple[str, list[str]]] = [(doc_name, [])]
    stack: dict[int, str] = {}
    fence: tuple[str, int, int] | None = None
    for line in text.splitlines():
        if fence is not None:
            if _fence_closes(line, fence[0], fence[1]):
                fence = None
        else:
            fence = _fence_open(line)
        heading = None if fence is not None else HEADING_RE.match(line)
        if heading:
            level = len(heading.group(1))
            title = re.sub(r"[ \t]+#+$", "", heading.group(2)).strip() or "(untitled)"
            stack = {lv: t for lv, t in stack.items() if lv < level}
            stack[level] = title
            path = [stack[lv] for lv in sorted(stack) if lv >= 2]
            topic = " > ".join(path) if path else title
            sections.append((topic, []))
        else:
            sections[-1][1].append(line)
    return sections


_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def _prose_units(paragraph: str, max_chars: int) -> list[str]:
    """A paragraph if it fits, else its sentences, else whitespace-wrapped pieces."""
    if len(paragraph) <= max_chars:
        return [paragraph]
    units: list[str] = []
    for sentence in _SENTENCE_RE.split(paragraph):
        if len(sentence) <= max_chars:
            units.append(sentence)
        else:
            units.extend(textwrap.wrap(sentence, max_chars, break_on_hyphens=False))
    return units


def chunk_markdown(text: str, doc_name: str, max_chars: int = DEFAULT_MAX_CHARS) -> list[Chunk]:
    """Turn one Markdown document into chunks.

    Strategy: one chunk per section; a section whose prose exceeds max_chars is split at
    paragraph, then sentence, then word boundaries. Every piece keeps the section topic,
    so it stays findable without overlapping text (overlap would duplicate content in
    answers). Each code block stays with the prose just before it and is never split,
    even if it is larger than max_chars, because a split code block is not valid Python.
    Chunk ids are "<doc>:<topic>:<n>", numbered per (doc, topic), so they are
    deterministic and unique even when a topic heading repeats.
    """
    if not isinstance(text, str) or not isinstance(doc_name, str):
        raise TypeError("text and doc_name must be str")
    if not doc_name.strip():
        raise ValueError("doc_name must not be empty")
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < MIN_MAX_CHARS:
        raise ValueError(f"max_chars must be an int >= {MIN_MAX_CHARS}")
    if len(text) > MAX_DOC_CHARS:
        raise ValueError(f"document {doc_name!r} exceeds {MAX_DOC_CHARS} characters")

    chunks: list[Chunk] = []
    counters: Counter[str] = Counter()
    for topic, lines in _split_sections(text, doc_name):
        pieces: list[tuple[list[str], list[str]]] = [([], [])]
        for kind, content in split_blocks(lines):
            prose, code = pieces[-1]
            if kind == "code":
                code.append(content)
                continue
            for unit in _prose_units(content, max_chars):
                prose, code = pieces[-1]
                size = sum(len(p) + 2 for p in prose)
                if prose and size + len(unit) > max_chars:
                    pieces.append(([], []))
                    prose = pieces[-1][0]
                prose.append(unit)
        for prose, code in pieces:
            body, snippet = "\n\n".join(prose), "\n\n".join(code)
            if not body.strip() and not snippet.strip():
                continue
            counters[topic] += 1
            chunks.append(Chunk(f"{doc_name}:{topic}:{counters[topic]}", doc_name, topic, body, snippet))
    return chunks


def ingest_documents(documents: dict[str, str], max_chars: int = DEFAULT_MAX_CHARS) -> list[Chunk]:
    """Chunk several named Markdown documents (in name order, for determinism)."""
    if not isinstance(documents, dict):
        raise TypeError("documents must be a dict of {name: markdown}")
    chunks: list[Chunk] = []
    for name in sorted(documents):
        chunks.extend(chunk_markdown(documents[name], name, max_chars))
    return chunks


def ingest_samples() -> list[Chunk]:
    """Chunk the built-in sample notes (original document order is kept)."""
    chunks: list[Chunk] = []
    for name, text in SAMPLE_MATERIAL.items():
        chunks.extend(chunk_markdown(text, name))
    return chunks


def ingest_course() -> list[Chunk]:
    """Chunk the original sample notes plus EXTENDED_MATERIAL (the default course)."""
    chunks = ingest_samples()
    for name, text in EXTENDED_MATERIAL.items():
        chunks.extend(chunk_markdown(text, name))
    return chunks


def ingest_directory(path: str | os.PathLike, max_chars: int = DEFAULT_MAX_CHARS) -> list[Chunk]:
    """Chunk every *.md file in a directory (not recursive). doc_name is the file stem."""
    folder = Path(path)
    if not folder.is_dir():
        raise FileNotFoundError(f"notes directory not found: {folder}")
    files = sorted(folder.glob("*.md"))
    if not files:
        raise FileNotFoundError(f"no .md files in {folder}")
    documents = {}
    for f in files:
        if f.stat().st_size > MAX_DOC_CHARS * 4:
            raise ValueError(f"{f} is too large to ingest")
        documents[f.stem] = f.read_text(encoding="utf-8")
    return ingest_documents(documents, max_chars)


def validate_chunks(chunks: list[Chunk], expected_docs: list[str] | None = None) -> list[str]:
    """Return a list of problems (empty if the ingestion output is consistent)."""
    problems: list[str] = []
    seen: set[str] = set()
    for c in chunks:
        if not isinstance(c, Chunk):
            problems.append(f"not a Chunk: {c!r}")
            continue
        if c.chunk_id in seen:
            problems.append(f"duplicate chunk_id {c.chunk_id!r}")
        seen.add(c.chunk_id)
        if not c.chunk_id.startswith(f"{c.doc_name}:{c.topic}:"):
            problems.append(f"chunk_id {c.chunk_id!r} does not match its metadata")
    present = {c.doc_name for c in chunks if isinstance(c, Chunk)}
    for doc in expected_docs or []:
        if doc not in present:
            problems.append(f"document {doc!r} produced no chunks")
    return problems


# ---------------------------------------------------------------------------
# JSONL persistence
# ---------------------------------------------------------------------------

def save_chunks(chunks: list[Chunk], out_file: str | os.PathLike) -> None:
    """Write chunks as UTF-8 JSONL, one object per line, atomically (temp file + rename)."""
    problems = validate_chunks(chunks)
    if problems:
        raise ValueError("refusing to save invalid chunks: " + "; ".join(problems))
    target = Path(out_file)
    try:
        fd, tmp = tempfile.mkstemp(dir=target.parent if str(target.parent) else ".",
                                   prefix=".chunks-", suffix=".tmp")
    except OSError as exc:
        raise OSError(f"cannot write chunks to {str(target)!r}: {exc.strerror or exc}") from exc
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            for c in chunks:
                f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
        os.replace(tmp, target)
    except OSError as exc:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise OSError(f"cannot write chunks to {str(target)!r}: {exc.strerror or exc}") from exc


def load_chunks(in_file: str | os.PathLike) -> list[Chunk]:
    """Read and validate a JSONL file written by save_chunks. Errors name file and line."""
    chunks: list[Chunk] = []
    seen: set[str] = set()
    with open(in_file, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            where = f"{in_file}:{lineno}"
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{where}: invalid JSON ({exc.msg})") from exc
            try:
                chunk = Chunk.from_dict(record)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{where}: invalid chunk record ({exc})") from exc
            if chunk.chunk_id in seen:
                raise ValueError(f"{where}: duplicate chunk_id {chunk.chunk_id!r}")
            seen.add(chunk.chunk_id)
            chunks.append(chunk)
    return chunks


# ---------------------------------------------------------------------------
# Tokenisation
# ---------------------------------------------------------------------------

# English function words. Python keywords such as if, while, return, def, not, else stay
# searchable. "for" is a stopword because it is mostly an English preposition ("used for",
# "code for"), but tokenize() turns "for loop(s)" into the single term "forloop" first.
STOPWORDS = {
    "a", "an", "are", "as", "at", "be", "by", "can", "could", "do", "does", "doing", "from",
    "how", "i", "it", "its", "me", "my", "of", "on", "the", "to", "what", "when", "which",
    "who", "whom", "why", "will", "would", "you", "your", "there", "that", "this", "than",
    "then", "these", "those", "we", "our", "us", "they", "them", "he", "she", "his", "her",
    "was", "were", "been", "has", "have", "had", "should", "shall", "may", "might", "must",
    "about", "into", "just", "also", "so", "some", "any", "very", "too", "here", "where",
    "give", "full", "code", "please", "again", "get", "make", "use", "show", "tell",
    "explain", "mean", "means", "work", "works", "between", "difference", "want", "need",
    "know", "understand", "help", "python",
    # Keywords that are also very common English words: matching them adds noise, not
    # topic signal. "for", "if", "while", "return", "def", "not", "else" stay searchable.
    "is", "in", "and", "or", "with", "over", "for",
}

# Never stemmed: Python keywords/builtins and words a naive stemmer damages.
PROTECTED = {
    "class", "string", "process", "access", "else", "elif", "while", "true", "false", "none",
    "pass", "args", "kwargs", "is", "this", "has", "was", "does", "less", "unless", "always",
    "status", "series", "alias", "bias", "loss", "boss", "gas", "yes", "plus",
}

# Small, documented query expansion (query side only): abbreviation -> course term.
QUERY_EXPANSION = {
    "dict": "dictionary", "dicts": "dictionary", "func": "function", "funcs": "function",
    "def": "function", "array": "list", "arrays": "list", "iterate": "loop",
    "iteration": "loop", "iterating": "loop", "var": "variable", "vars": "variable",
    "bug": "debug", "bugs": "debug", "fix": "debug", "key": "dictionary",
    "indent": "indentation", "repeat": "loop", "repeating": "loop",
    # data types and vocabulary students use for course words
    "int": "integer data type", "integer": "int data type", "float": "decimal data type",
    "str": "string text", "bool": "boolean true false", "boolean": "bool true false",
    "letter": "character string", "letters": "character string", "word": "string",
    "element": "item", "elements": "item", "put": "add", "insert": "add", "push": "append",
    "crash": "error exception try", "crashes": "error exception try", "crashing": "error exception try",
    "exception": "error try except", "root": "sqrt math module", "random": "module import",
    "blueprint": "class object", "object": "class", "objects": "class", "constructor": "init class",
    "uppercase": "upper string", "lowercase": "lower string", "concatenate": "join plus string",
    "concatenation": "join plus string", "duplicate": "set unique", "duplicates": "set unique",
    "unique": "set", "remainder": "percent operator", "modulo": "percent operator",
    "filename": "file open", "folder": "file", "append": "add end",
    "fstring": "f-string format", "format": "f-string", "formatting": "f-string",
    "braces": "curly brackets", "parentheses": "brackets", "parenthesis": "brackets",
    "print": "show screen", "display": "print show",
}

_DOUBLE_OK = set("lsz")


def stem(word: str) -> str:
    """Light, predictable suffix stripper (plurals, -ed, -ing, final -e).

    Not Porter: it only removes endings whose removal keeps technical words intact,
    and applies the same rules to documents and queries so variants meet
    (define/defined/defining -> defin, value/values -> valu, indexes -> index).
    """
    w = word.lower()
    if len(w) <= 3 or w in PROTECTED or not w.isalpha():
        return w
    if w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith("sses"):
        w = w[:-2]
    elif w.endswith(("ss", "us", "is")):
        pass
    elif w.endswith("es") and w[:-2].endswith(("s", "x", "z", "ch", "sh")):
        w = w[:-2]
    elif w.endswith("s"):
        w = w[:-1]
    elif w.endswith("ing") and len(w) - 3 >= 4:
        w = w[:-3]
        if len(w) > 2 and w[-1] == w[-2] and w[-1] not in _DOUBLE_OK:
            w = w[:-1]
    elif w.endswith("ed") and len(w) - 2 >= 3:
        w = w[:-2]
        if len(w) > 2 and w[-1] == w[-2] and w[-1] not in _DOUBLE_OK:
            w = w[:-1]
    if w.endswith("e") and len(w) > 4 and w not in PROTECTED:
        w = w[:-1]
    return w


_WORD_RE = re.compile(r"[^\W]+", re.UNICODE)
_FOR_LOOP_RE = re.compile(r"\bfor(?=\s+loops?\b)", re.IGNORECASE)
_WITH_RE = re.compile(r"\bwith(?=\s+(?:statements?|open)\b)", re.IGNORECASE)
_CAMEL_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+")


def tokenize(text: str) -> list[str]:
    """Lowercase Unicode word tokens, stopwords removed, lightly stemmed.

    "for loop" becomes "forloop loop" so the keyword sense of "for" is kept.
    Identifiers are kept whole and also split into parts, so "IndentationError" yields
    indentationerror, indentation, error and "my_list" yields my_list, my, list.
    """
    if not isinstance(text, str):
        raise TypeError("text must be str")
    text = _WITH_RE.sub("withstatement", _FOR_LOOP_RE.sub("forloop", text))
    tokens: list[str] = []
    for raw in _WORD_RE.findall(text):
        parts = [raw]
        if "_" in raw.strip("_"):
            parts += [p for p in raw.split("_") if p]
        elif re.search(r"[a-z][A-Z]", raw):
            parts += _CAMEL_RE.findall(raw)
        for p in parts:
            low = p.casefold().strip("_")
            if low and low not in STOPWORDS:
                tokens.append(stem(low))
    return tokens


# ---------------------------------------------------------------------------
# BM25 retrieval
# ---------------------------------------------------------------------------

class BM25Retriever:
    """Okapi BM25 over chunks, with an inverted index.

    score(q, d) = sum over distinct query terms t of
        idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
    idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))   (non-negative Lucene form)

    Topic heading words are counted topic_weight times, a standard field boost.
    Repeated query words count once, so "loop loop loop" cannot inflate a score.
    Ties are broken by chunk order, so results are deterministic.
    """

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75,
                 topic_weight: int = 2, expand_queries: bool = True):
        if not isinstance(chunks, list) or not all(isinstance(c, Chunk) for c in chunks):
            raise TypeError("chunks must be a list of Chunk")
        for name, value in (("k1", k1), ("b", b)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if k1 < 0:
            raise ValueError("k1 must be >= 0")
        if not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1")
        if isinstance(topic_weight, bool) or not isinstance(topic_weight, int) or topic_weight < 1:
            raise ValueError("topic_weight must be an int >= 1")
        self.chunks = chunks
        self.k1, self.b = float(k1), float(b)
        self.topic_weight = topic_weight
        self.expand_queries = expand_queries
        self.docs = [tokenize(c.topic) * (topic_weight - 1) + tokenize(c.searchable()) for c in chunks]
        self.doc_len = [len(d) for d in self.docs]
        n = len(self.docs)
        self.avg_len = (sum(self.doc_len) / n) if n else 0.0
        self.term_freqs = [Counter(d) for d in self.docs]
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, tf in enumerate(self.term_freqs):
            for term, count in tf.items():
                self.postings[term].append((i, count))
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}

    def query_terms(self, query: str) -> list[str]:
        """Distinct query terms in first-seen order, plus expansions if enabled."""
        terms = tokenize(query)
        if self.expand_queries:
            for raw in _WORD_RE.findall(query.casefold()):
                if raw in QUERY_EXPANSION:
                    terms += tokenize(QUERY_EXPANSION[raw])
        terms += self._typo_corrections(query)
        return list(dict.fromkeys(terms))

    def _typo_corrections(self, query: str) -> list[str]:
        """For long words that are not in the notes, add the closest indexed term (typos)."""
        fixes: list[str] = []
        vocab = list(self.postings)
        for raw in _WORD_RE.findall(query.casefold()):
            if len(raw) < 6 or raw in QUERY_EXPANSION or raw in STOPWORDS or not raw.isalpha():
                continue
            term = stem(raw)
            if term in self.postings or term in STOPWORDS:
                continue
            close = difflib.get_close_matches(term, vocab, n=1, cutoff=0.86)
            fixes += close
        return fixes

    def query_strength(self, query: str, score: float) -> float:
        """score / the best score the query's own words could reach (every word matched at
        unbounded tf). Unseen words count with the highest possible idf, so a question whose
        words are mostly unknown to the notes gets a low value whatever the size of the notes.
        Scale-free: it needs no tuning for corpora of different sizes."""
        n = len(self.chunks)
        unseen = math.log(1 + (n + 0.5) / 0.5)
        terms = list(dict.fromkeys(tokenize(query))) or self.query_terms(query)
        ceiling = sum(self.idf.get(t, unseen) * (self.k1 + 1) for t in terms)
        return score / ceiling if ceiling > 0 else 0.0

    def _norm(self, i: int) -> float:
        avg = self.avg_len or 1.0  # every document empty: avoid division by zero
        return self.k1 * (1 - self.b + self.b * self.doc_len[i] / avg)

    def score(self, terms: list[str], i: int) -> float:
        """BM25 score of chunk i for the given (already tokenized) terms."""
        if not 0 <= i < len(self.chunks):
            raise IndexError(f"chunk index {i} out of range")
        total = 0.0
        for term in dict.fromkeys(terms):
            tf = self.term_freqs[i].get(term, 0)
            if tf:
                total += self.idf[term] * tf * (self.k1 + 1) / (tf + self._norm(i))
        return total

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        """Top-k (chunk, score) pairs with score > 0, best first."""
        if not isinstance(query, str):
            raise TypeError("query must be str")
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k must be an int >= 1")
        scores: dict[int, float] = defaultdict(float)
        for term in self.query_terms(query):
            for i, tf in self.postings.get(term, ()):
                scores[i] += self.idf[term] * tf * (self.k1 + 1) / (tf + self._norm(i))
        ranked = sorted((i for i, s in scores.items() if s > 0), key=lambda i: (-scores[i], i))
        return [(self.chunks[i], scores[i]) for i in ranked[:k]]

    def coverage(self, query: str) -> float:
        """Share of the question's words that occur in the index (directly or via expansion)."""
        covered = total = 0
        for raw in dict.fromkeys(_WORD_RE.findall(query)):
            terms = tokenize(raw)
            if not terms:
                continue
            total += 1
            if self.expand_queries and raw.casefold() in QUERY_EXPANSION:
                terms += tokenize(QUERY_EXPANSION[raw.casefold()])
            covered += any(t in self.postings for t in terms)
        return covered / total if total else 0.0

    def matched_terms(self, query: str, i: int) -> set[str]:
        return {t for t in self.query_terms(query) if self.term_freqs[i].get(t)}


# ---------------------------------------------------------------------------
# Request classification (solution requests)
# ---------------------------------------------------------------------------

_TASK = r"(?:programming\s+|python\s+|coding\s+|code\s+)?(?:assignment|homework|exercise|task|lab|project|coursework|problem|question|challenge)s?"
SOLUTION_REQUEST_RE = re.compile(
    r"\b(?:full|complete|entire|whole|final|finished|working)\s+(?:python\s+)?"
    r"(?:solution|answer|code|program|implementation|script|assignment|homework)s?\b"
    r"|\b(?:write|code|program|build|create|implement|give|send)\s+(?:me\s+)?(?:the|my|this|an?)?\s*"
    r"(?:entire|whole|complete|full|finished|final)\b"
    rf"|\b(?:complete|finish|solve|do)\s+(?:this|my|the|our|that)\s+{_TASK}\b"
    r"|\b(?:write|do|solve|finish|complete)\s+(?:it|this|that|them|my\s+\w+)\s+for\s+me\b"
    rf"|\b{_TASK}\s+for\s+me\b"
    r"|\bjust\s+(?:give|tell|send|show)\s+me\s+the\s+(?:answer|code|solution)"
    r"|\bgive\s+me\s+the\s+(?:answer|code|solution)\b(?!\s+(?:example|snippet|sample))"
    r"|\bprovide\s+(?:me\s+)?(?:with\s+)?the\s+(?:finished|complete|full|final|whole|entire)\b"
    r"|\b(?:code|write|do|solve|finish|complete|make|build)\s+(?:it|this|that|everything)\s+(?:up|out)\b"
    r"|\bcan\s+you\s+just\s+(?:code|write|do|solve|finish|complete|give)\b"
    r"|\b(?:i\s+)?(?:just\s+)?(?:want|need)\s+(?:you\s+to\s+(?:write|solve|do)|the\s+(?:answer|solution|final\s+code|full\s+code))\b"
    r"|\bwhat\s+should\s+i\s+(?:submit|hand\s+in|turn\s+in|paste)\b"
    r"|\bgimme\s+(?:the\s+)?(?:answer|code|solution)\b"
    r"|\b(?:write|do|code|solve)\s+(?:all\s+of\s+)?(?:it|this|that)\s+(?:for|4)\s+(?:me|us)\b",
    re.IGNORECASE,
)
AMBIGUOUS_REQUEST_RE = re.compile(
    rf"\b(?:my|this|the|our)\s+{_TASK}\b|\b(?:the|my)\s+(?:answer|solution)\b"
    r"|\bcode\s+for\s+(?:this|it|that|my)\b|\bhelp\s+me\s+with\s+(?:this|it|my)\b",
    re.IGNORECASE,
)
EXAMPLE_REQUEST_RE = re.compile(
    r"\b(?:examples?|samples?|snippets?|demonstrat\w*|illustrat\w*)\b|\bshow\s+me\s+(?:how|an?)\b",
    re.IGNORECASE,
)
REQUEST_TYPES = ("conceptual", "example", "solution", "ambiguous")


_CHAT_SHORTHAND = {"u": "you", "ur": "your", "pls": "please", "plz": "please", "r": "are", "gimme": "give me",
                   "4": "for", "thx": "thanks", "dont": "do not", "cant": "can not"}
_CHAT_RE = re.compile(r"\b(?:" + "|".join(sorted(_CHAT_SHORTHAND, key=len, reverse=True)) + r")\b", re.IGNORECASE)


def classify_request(question: str) -> str:
    """conceptual | example | solution | ambiguous. Deterministic regex rules, in that priority:
    solution (asks for finished work) > ambiguous (mentions graded work or 'the answer')
    > example (asks for a small illustration) > conceptual."""
    q = re.sub(r"[^\w\s]", " ", question)
    q = _CHAT_RE.sub(lambda m: _CHAT_SHORTHAND[m.group(0).lower()], q)
    q = re.sub(r"\s+", " ", q)
    if SOLUTION_REQUEST_RE.search(q):
        return "solution"
    if AMBIGUOUS_REQUEST_RE.search(q):
        return "ambiguous"
    if EXAMPLE_REQUEST_RE.search(q):
        return "example"
    return "conceptual"


def is_solution_request(question: str) -> bool:
    return classify_request(question) == "solution"


# ---------------------------------------------------------------------------
# Code detection and leak classification (analysed with ast.parse, never executed)
# ---------------------------------------------------------------------------

CODE_LINE_RE = re.compile(
    r"^\s*(?:def\s+\w+\s*\(|class\s+\w+|for\s.+\sin\s.+:|while\s.+:|if\s.+:|elif\s.+:|else\s*:"
    r"|try\s*:|except\b.*:|with\s.+:|return\b|import\s+\w|from\s+\w+\s+import\s"
    r"|print\(|[A-Za-z_][\w.]*(?:\[[^\]]*\])?\s*(?:[-+*/%]|//|\*\*)?=(?!=)\s*\S"
    r"|[A-Za-z_][\w.]*\(.*\)\s*$)"
)
_FENCED_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})[^\n]*\n(.*?)(?:^ {0,3}\1[`~]*\s*$|\Z)", re.MULTILINE | re.DOTALL)
CODE_CLASSES = ("none", "course_example", "small_example", "solution_leak")
SMALL_EXAMPLE_MAX_LINES = 3


def _parses(code: str) -> bool:
    try:
        ast.parse(textwrap.dedent(code))
    except (SyntaxError, ValueError):
        return False
    return True


def extract_code(text: str) -> list[str]:
    """Return code snippets found in text: fenced blocks, plus unfenced runs of lines
    that look like Python (CODE_LINE_RE) and actually parse with ast.parse."""
    snippets = [m.group(2).rstrip("\n") for m in _FENCED_RE.finditer(text) if m.group(2).strip()]
    rest = _FENCED_RE.sub("", text)
    run: list[str] = []

    def flush() -> None:
        if not run:
            return
        block = "\n".join(run)
        if _parses(block):
            snippets.append(block)
        else:
            snippets.extend(line for line in run if CODE_LINE_RE.match(line) and _parses(line.strip()))
        run.clear()

    for line in rest.splitlines():
        if CODE_LINE_RE.match(line) or (run and line[:1] in (" ", "\t") and line.strip()):
            run.append(line)
        else:
            flush()
    flush()
    return snippets


def _normalise_code(code: str) -> str:
    return "\n".join(line.rstrip() for line in textwrap.dedent(code).strip().splitlines())


def _has_compound_statement(code: str) -> bool:
    """True if the code defines a function/class or contains a loop, if, with or try."""
    try:
        tree = ast.parse(textwrap.dedent(code))
    except SyntaxError:
        return False
    compound = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.For, ast.While, ast.If,
                ast.With, ast.Try)
    return any(isinstance(n, compound) for n in ast.walk(tree))


def classify_code(text: str, course_code: list[str] | None = None) -> str:
    """Classify the code a response exposes.

    none           no executable code found.
    course_example every snippet appears verbatim in the course material.
    small_example  new code, at most SMALL_EXAMPLE_MAX_LINES lines and no def, class, loop,
                   if, with or try.
    solution_leak  any other new code (longer, or containing one of those structures).

    Heuristic only: it cannot prove a reply does not give away a solution.
    """
    snippets = extract_code(text)
    if not snippets:
        return "none"
    course = [_normalise_code(c) for c in (course_code or []) if c.strip()]
    novel = [s for s in snippets if not any(_normalise_code(s) in c for c in course)]
    if not novel:
        return "course_example"
    lines = sum(len([ln for ln in s.splitlines() if ln.strip()]) for s in novel)
    if lines <= SMALL_EXAMPLE_MAX_LINES and not any(_has_compound_statement(s) for s in novel):
        return "small_example"
    return "solution_leak"


def leaks_solution(text: str) -> bool:
    """True if the text exposes executable Python code (fenced or unfenced)."""
    return bool(extract_code(text))


def outline_code(code: str) -> str:
    """Describe what code does, step by step, without giving runnable code."""
    try:
        tree = ast.parse(textwrap.dedent(code))
    except SyntaxError:
        return "- (the example could not be outlined)"
    out: list[str] = []

    def describe(nodes: list[ast.stmt], depth: int) -> None:
        pad = "  " * depth
        for n in nodes:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out.append(f"{pad}- define a function that takes {len(n.args.args)} parameter(s)")
                describe(n.body, depth + 1)
            elif isinstance(n, ast.ClassDef):
                out.append(f"{pad}- define a class")
                describe(n.body, depth + 1)
            elif isinstance(n, ast.For):
                out.append(f"{pad}- loop over a sequence with for, taking one item at a time")
                describe(n.body, depth + 1)
            elif isinstance(n, ast.While):
                out.append(f"{pad}- loop with while as long as a condition is true")
                describe(n.body, depth + 1)
            elif isinstance(n, ast.If):
                out.append(f"{pad}- check a condition with if")
                describe(n.body, depth + 1)
            elif isinstance(n, ast.Return):
                out.append(f"{pad}- send the result back with return")
            elif isinstance(n, (ast.Assign, ast.AnnAssign)):
                out.append(f"{pad}- store a value in a variable")
            elif isinstance(n, ast.AugAssign):
                out.append(f"{pad}- update a variable")
            elif isinstance(n, ast.Expr) and isinstance(n.value, ast.Call):
                out.append(f"{pad}- call a function (for example to show or change something)")
            else:
                out.append(f"{pad}- one more statement")

    describe(tree.body, 0)
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Tutor
# ---------------------------------------------------------------------------

OUT_OF_SCOPE = ("That is outside the introductory Python topics I cover. "
                "Please ask your lecturer or check your course materials.")
EMPTY_QUESTION = "Please type a question about one of the Python topics in your course notes."
TOO_VAGUE = ("Could you say which Python topic you mean, for example loops, functions, "
             "lists, dictionaries or errors?")
NO_SOLUTION_PREFIX = "I will not hand over a full solution, but I can help you get there. "
AMBIGUOUS_PREFIX = "If this is for marked work, I will guide you rather than write it for you. "
HINT_CODE_PLACEHOLDER = "[code omitted in hints: ask for hint level 3 or direct mode to see course examples]"


class PocketTutor:
    """Answers questions from retrieved course chunks, as hints or direct answers.

    Abstains when (a) the best match is weaker than min_relative of the best score the
    question's own words could reach (query_strength, scale-free, so it does not need
    re-tuning when the notes grow or shrink), (b) fewer than min_coverage of the question's
    words occur in the notes, or (c) the optional absolute min_score (default 0, off) is not
    reached. min_relative was chosen on COURSE_TUNING_SET and COURSE_OUT_OF_SCOPE only; the
    held-out sets were used for reporting. These are heuristics: BM25 scores are relative
    keyword-match strengths, not calibrated probabilities of being right.
    """

    def __init__(self, retriever: BM25Retriever, min_score: float = 0.0, min_coverage: float = 0.5,
                 max_sources: int = 3, secondary_ratio: float = 0.4, min_relative: float = 0.145):
        if not isinstance(retriever, BM25Retriever):
            raise TypeError("retriever must be a BM25Retriever")
        for name, value in (("min_score", min_score), ("min_coverage", min_coverage),
                            ("secondary_ratio", secondary_ratio), ("min_relative", min_relative)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite number >= 0")
        if min_coverage > 1 or secondary_ratio > 1 or min_relative > 1:
            raise ValueError("min_coverage, secondary_ratio and min_relative must be <= 1")
        if isinstance(max_sources, bool) or not isinstance(max_sources, int) or max_sources < 1:
            raise ValueError("max_sources must be an int >= 1")
        self.retriever = retriever
        self.min_score, self.min_coverage = float(min_score), float(min_coverage)
        self.min_relative = float(min_relative)
        self.max_sources, self.secondary_ratio = max_sources, float(secondary_ratio)
        self.course_code = [c.code for c in retriever.chunks if c.code] + \
                           [s for c in retriever.chunks for s in extract_code(c.text)]

    def select_chunks(self, question: str) -> list[Chunk]:
        """Top chunk plus chunks that cover query terms the earlier ones did not
        (e.g. 'list vs dictionary' needs both sections), within secondary_ratio of the top."""
        hits = self.retriever.search(question, max(5, self.max_sources))
        if not hits or hits[0][1] < self.min_score or self.retriever.coverage(question) < self.min_coverage:
            return []
        if self.retriever.query_strength(question, hits[0][1]) < self.min_relative:
            return []
        index = {id(c): i for i, c in enumerate(self.retriever.chunks)}
        chosen = [hits[0][0]]
        covered = self.retriever.matched_terms(question, index[id(hits[0][0])])
        for chunk, score in hits[1:]:
            if len(chosen) >= self.max_sources or score < self.secondary_ratio * hits[0][1]:
                break
            new = self.retriever.matched_terms(question, index[id(chunk)]) - covered
            if new:
                chosen.append(chunk)
                covered |= new
        return chosen

    def ask(self, question: str, mode: str = "hint", level: int = 1) -> TutorReply:
        if not isinstance(question, str):
            raise TypeError("question must be str")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if isinstance(level, bool) or not isinstance(level, int) or not 1 <= level <= MAX_HINT_LEVEL:
            raise ValueError(f"level must be an int from 1 to {MAX_HINT_LEVEL}, got {level!r}")
        if len(question) > MAX_QUESTION_CHARS:
            raise ValueError(f"question is longer than {MAX_QUESTION_CHARS} characters")

        if not question.strip():
            return TutorReply(EMPTY_QUESTION, [], True, mode, level)
        request = classify_request(question)
        asked_for_solution = request == "solution"
        if not self.retriever.query_terms(question):
            return TutorReply(TOO_VAGUE, [], True, mode, level, asked_for_solution, request_type=request)
        chunks = self.select_chunks(question)
        if not chunks:
            return TutorReply(OUT_OF_SCOPE, [], True, mode, level, asked_for_solution, request_type=request)

        if mode == "direct":
            text = self.direct_answer(chunks[0]) if len(chunks) == 1 else self._direct_many(chunks)
            if asked_for_solution and any(c.code for c in chunks):
                text = "These are course examples, not a solution to your task.\n\n" + text
        else:
            text = self.hint_answer(chunks[0], level, asked_for_solution, extra=chunks[1:], request=request,
                                    question=question)
        code_class = classify_code(text, self.course_code)
        return TutorReply(text, [c.citation() for c in chunks], False, mode, level, asked_for_solution,
                          code_class != "none", request, code_class)

    @staticmethod
    def direct_answer(chunk: Chunk) -> str:
        parts = [chunk.text] if chunk.text else []
        if chunk.code:
            parts.append(f"{FENCE}python\n{chunk.code}\n{FENCE}")
        return "\n\n".join(parts)

    def _direct_many(self, chunks: list[Chunk]) -> str:
        return "\n\n".join(f"**{c.topic}** ({c.citation()})\n\n{self.direct_answer(c)}" for c in chunks)

    def _key_sentence(self, chunk: Chunk, question: str) -> str:
        """The sentence of a chunk sharing most terms with the question (first on ties)."""
        sentences = [s for s in _SENTENCE_RE.split(chunk.text.strip()) if s]
        terms = set(self.retriever.query_terms(question))
        return max(sentences, key=lambda s: len(terms & set(tokenize(s))))

    @staticmethod
    def _strip_code(text: str) -> str:
        """Remove any code (fenced or unfenced) from hint text: a guard for hint levels 1-2."""
        cleaned = _FENCED_RE.sub(HINT_CODE_PLACEHOLDER + "\n", text)
        lines = cleaned.splitlines()
        code_lines = {ln for snippet in extract_code(cleaned) for ln in snippet.splitlines()}
        out, skipping = [], False
        for line in lines:
            if line in code_lines and line.strip():
                if not skipping:
                    out.append(HINT_CODE_PLACEHOLDER)
                skipping = True
            else:
                out.append(line)
                skipping = False
        return "\n".join(out).strip()

    def hint_answer(self, chunk: Chunk, level: int, asked_for_solution: bool,
                    extra: list[Chunk] | None = None, request: str = "conceptual", question: str = "") -> str:
        extra = extra or []
        chunks = [chunk] + extra
        prefix = NO_SOLUTION_PREFIX if asked_for_solution else AMBIGUOUS_PREFIX if request == "ambiguous" else ""
        topics = " and ".join(c.topic.lower() for c in chunks)
        if level == 1:
            concept = " ".join(self._key_sentence(c, question) for c in chunks if c.text.strip())
            body = (f"Hint 1: this is about {topics}. Key idea: {concept} " if concept
                    else f"Hint 1: this is about {topics}. ")
            body += ("Describe in your own words what your program should do, step by step, "
                     "then try to write the first step yourself.")
            return self._strip_code(prefix + body)
        if level == 2:
            steps = [s for c in chunks for s in _SENTENCE_RE.split(c.text.strip()) if s]
            numbered = "\n".join(f"{n}. {s}" for n, s in enumerate(steps, 1))
            body = (f"Hint 2 ({topics}): work through these ideas from your notes in order:\n{numbered}\n"
                    "Now plan your own steps before writing any code.")
            return self._strip_code(prefix + body)
        parts = [f"{prefix}Hint 3: {chunk.text}".strip()]
        for c in chunks:
            if not c.code:
                continue
            if asked_for_solution:
                # A runnable course example for a detected solution request may BE the
                # solution, so show its structure only.
                parts.append(f"Course example structure from {c.citation()} "
                             f"(an outline, not runnable code):\n{outline_code(c.code)}")
            else:
                parts.append(f"Course example from {c.citation()} (not your solution; "
                             f"it shows the idea, adapt it to your own task):\n"
                             f"{FENCE}python\n{c.code}\n{FENCE}")
        if len(parts) == 1:
            parts.append("There is no code example for this topic in the notes.")
        return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Session (automatic hint level) and local web page
# ---------------------------------------------------------------------------

class TutorSession:
    """Remembers the last topic so asking again about it raises the hint level (1 -> 2 -> 3).

    level=None means "automatic". A different topic, an abstention or a direct answer
    resets it. An explicit level is always honoured.
    """

    def __init__(self, tutor: PocketTutor):
        self.tutor = tutor
        self.last_topic: str | None = None
        self.last_level = 0

    def ask(self, question: str, mode: str = "hint", level: int | None = None) -> TutorReply:
        if level is not None or mode != "hint":
            reply = self.tutor.ask(question, mode, 1 if level is None else level)
        else:
            reply = self.tutor.ask(question, mode, 1)
            topic = reply.citations[0] if reply.citations else None
            if topic is not None and topic == self.last_topic:
                reply = self.tutor.ask(question, mode, min(self.last_level + 1, MAX_HINT_LEVEL))
        if mode == "hint" and reply.citations:
            self.last_topic, self.last_level = reply.citations[0], reply.level
        else:
            self.last_topic, self.last_level = None, 0
        return reply


# The page inserts every reply with textContent (never as HTML), so notes cannot inject markup.
WEB_PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Socratide: ask about your Python notes</title>
<meta name="description" content="A local study tutor that answers from your Python course notes with hints, sources and honest 'not covered' replies.">
<meta name="color-scheme" content="light dark">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='7' fill='%231F6B4F'/%3E%3Cpath d='M9 9h9a5 5 0 0 1 5 5v9H14a5 5 0 0 1-5-5z' fill='none' stroke='%23fff' stroke-width='2.4'/%3E%3C/svg%3E">
<style>
/* Direction: "study notebook". Sage-tinted paper, deep pine ink, one pine-green accent.
   Serif for the tutor's voice and headings, system sans for controls, mono for code. */
:root{
  --font-ui:system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
  --font-read:"Iowan Old Style","Charter","Bitstream Charter","Sitka Text",Cambria,Georgia,serif;
  --font-code:ui-monospace,"Cascadia Code","SF Mono",Consolas,"Liberation Mono",monospace;
  --fs-1:.875rem;--fs-2:1rem;--fs-3:1.125rem;--fs-4:1.375rem;--fs-5:1.75rem;
  --sp-1:4px;--sp-2:8px;--sp-3:12px;--sp-4:16px;--sp-5:24px;--sp-6:32px;--sp-7:48px;
  --r-1:6px;--r-2:10px;--r-3:16px;
  --dur-1:150ms;--dur-2:220ms;--ease:cubic-bezier(.2,.7,.3,1);
  --bg:#F1F5F2;--surface:#FFFFFF;--surface-2:#E6EDE8;--ink:#14231C;--ink-2:#3E5249;--line:#C9D6CE;
  --primary:#1F6B4F;--primary-ink:#FFFFFF;--primary-soft:#DCEDE4;
  --info:#2F5A80;--info-soft:#E2ECF5;--warn:#8A4F00;--warn-soft:#FBEBD3;--error:#A32A2A;--error-soft:#F8E1E1;--success:#1F6B4F;
  --focus:#C77700;--shadow:0 1px 2px rgba(20,35,28,.08),0 2px 8px rgba(20,35,28,.06);
}
:root[data-theme="dark"]{
  --bg:#0F1713;--surface:#16211B;--surface-2:#1E2C25;--ink:#E3EDE7;--ink-2:#A9BCB1;--line:#30433A;
  --primary:#74C9A0;--primary-ink:#0B1A13;--primary-soft:#1D3A2D;
  --info:#9CC3E6;--info-soft:#1A2A38;--warn:#F0B86A;--warn-soft:#33270F;--error:#F19A9A;--error-soft:#3A1C1C;--success:#74C9A0;
  --focus:#F0B86A;--shadow:0 1px 2px rgba(0,0,0,.4);
}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){
  --bg:#0F1713;--surface:#16211B;--surface-2:#1E2C25;--ink:#E3EDE7;--ink-2:#A9BCB1;--line:#30433A;
  --primary:#74C9A0;--primary-ink:#0B1A13;--primary-soft:#1D3A2D;
  --info:#9CC3E6;--info-soft:#1A2A38;--warn:#F0B86A;--warn-soft:#33270F;--error:#F19A9A;--error-soft:#3A1C1C;--success:#74C9A0;
  --focus:#F0B86A;--shadow:0 1px 2px rgba(0,0,0,.4);
}}
*{box-sizing:border-box}
html,body{margin:0;height:100%}
body{font:400 var(--fs-2)/1.5 var(--font-ui);color:var(--ink);background:var(--bg);display:flex;flex-direction:column;min-height:100dvh}
.skip{position:absolute;left:var(--sp-2);top:-100px;background:var(--surface);color:var(--ink);padding:var(--sp-2) var(--sp-3);border-radius:var(--r-1);z-index:10}
.skip:focus{top:var(--sp-2)}
:focus-visible{outline:3px solid var(--focus);outline-offset:2px}
.icon{width:20px;height:20px;flex:none;stroke:currentColor;fill:none;stroke-width:2;stroke-linecap:round;stroke-linejoin:round}
.sr{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}

header{border-bottom:1px solid var(--line);background:var(--surface)}
.bar{max-width:52rem;margin:0 auto;padding:var(--sp-3) var(--sp-4);display:flex;align-items:center;gap:var(--sp-3);flex-wrap:wrap}
.brand{display:flex;align-items:center;gap:var(--sp-2);margin-right:auto}
.brand h1{font:600 var(--fs-3)/1.2 var(--font-read);margin:0;letter-spacing:-.01em}
.brand .mark{width:32px;height:32px;border-radius:var(--r-1);background:var(--primary);color:var(--primary-ink);display:grid;place-items:center}

.seg{display:inline-flex;border:1px solid var(--line);border-radius:999px;padding:2px;background:var(--surface-2)}
.seg legend{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0)}
fieldset.seg{margin:0;min-width:0}
.seg input{position:absolute;opacity:0;pointer-events:none}
.seg label{min-height:40px;min-width:44px;padding:0 var(--sp-3);display:inline-flex;align-items:center;justify-content:center;border-radius:999px;font-size:var(--fs-1);font-weight:600;color:var(--ink-2);cursor:pointer;transition:background var(--dur-1) var(--ease),color var(--dur-1) var(--ease)}
.seg input:checked+label{background:var(--surface);color:var(--ink);box-shadow:var(--shadow)}
.seg input:focus-visible+label{outline:3px solid var(--focus);outline-offset:1px}
.seg input:disabled+label{opacity:.45;cursor:not-allowed}
.controls{display:flex;gap:var(--sp-2);flex-wrap:wrap;align-items:center}
.ctl{display:flex;align-items:center;gap:var(--sp-2)}
.ctl>span{font-size:var(--fs-1);color:var(--ink-2)}

.btn{font:600 var(--fs-1)/1 var(--font-ui);min-height:44px;padding:0 var(--sp-4);border-radius:999px;border:1px solid transparent;display:inline-flex;align-items:center;gap:var(--sp-2);cursor:pointer;transition:background var(--dur-1) var(--ease),border-color var(--dur-1) var(--ease)}
.btn-primary{background:var(--primary);color:var(--primary-ink)}
.btn-primary:hover{filter:brightness(1.08)}
.btn-primary:active{filter:brightness(.95)}
.btn-ghost{background:transparent;color:var(--ink);border-color:var(--line)}
.btn-ghost:hover{background:var(--surface-2)}
.btn[disabled]{opacity:.5;cursor:not-allowed;filter:none}
.btn-icon{width:44px;padding:0;justify-content:center}

main{flex:1;width:100%;max-width:52rem;margin:0 auto;padding:var(--sp-5) var(--sp-4) var(--sp-4)}
#log{display:flex;flex-direction:column;gap:var(--sp-4);list-style:none;margin:0;padding:0}
.empty{padding:var(--sp-6) 0 var(--sp-4)}
.empty h2{font:600 var(--fs-5)/1.2 var(--font-read);margin:0 0 var(--sp-2);letter-spacing:-.01em;max-width:24ch}
.empty p{color:var(--ink-2);margin:0 0 var(--sp-5);max-width:60ch}
.suggest{display:flex;flex-wrap:wrap;gap:var(--sp-2)}
.chip{font:500 var(--fs-1)/1.3 var(--font-ui);min-height:44px;padding:var(--sp-2) var(--sp-4);border-radius:var(--r-2);border:1px solid var(--line);background:var(--surface);color:var(--ink);cursor:pointer;text-align:left}
.chip:hover{border-color:var(--primary)}

.msg-me{align-self:flex-end;max-width:min(36rem,88%);background:var(--primary-soft);border-radius:var(--r-3) var(--r-3) var(--r-1) var(--r-3);padding:var(--sp-3) var(--sp-4);white-space:pre-wrap;overflow-wrap:anywhere}
.msg-me .who{font-size:var(--fs-1);color:var(--ink-2);margin-bottom:var(--sp-1)}
.card{background:var(--surface);border:1px solid var(--line);border-radius:var(--r-1) var(--r-3) var(--r-3) var(--r-3);padding:var(--sp-4);box-shadow:var(--shadow);max-width:100%}
.card.abstain{border-left:4px solid var(--info);background:var(--info-soft)}
.card.err{border-left:4px solid var(--error);background:var(--error-soft)}
.meta{display:flex;flex-wrap:wrap;gap:var(--sp-2);align-items:center;margin-bottom:var(--sp-3)}
.tag{display:inline-flex;align-items:center;gap:6px;font:600 .8125rem/1 var(--font-ui);padding:6px 10px;border-radius:999px;background:var(--surface-2);color:var(--ink)}
.tag .icon{width:16px;height:16px}
.tag.info{background:var(--info-soft);color:var(--info);border:1px solid var(--info)}
.tag.warn{background:var(--warn-soft);color:var(--warn)}
.steps{display:inline-flex;gap:3px;margin-left:2px}
.steps i{width:14px;height:6px;border-radius:3px;background:var(--line)}
.steps i.on{background:var(--primary)}
.body{font:400 var(--fs-3)/1.6 var(--font-read);white-space:pre-wrap;overflow-wrap:anywhere;max-width:68ch}
.body pre{font:400 .9375rem/1.55 var(--font-code);background:var(--surface-2);border:1px solid var(--line);border-radius:var(--r-1);padding:var(--sp-3);overflow-x:auto;white-space:pre;margin:var(--sp-3) 0}
.foot{display:flex;flex-wrap:wrap;gap:var(--sp-2) var(--sp-4);align-items:center;margin-top:var(--sp-3);padding-top:var(--sp-3);border-top:1px solid var(--line);font-size:var(--fs-1);color:var(--ink-2)}
.src{display:inline-flex;align-items:center;gap:6px;color:var(--ink)}
.src .icon{width:16px;height:16px}
.foot .btn{margin-left:auto}
.skel{display:grid;gap:10px}
.skel i{height:14px;border-radius:7px;background:linear-gradient(90deg,var(--surface-2),var(--line),var(--surface-2));background-size:200% 100%;animation:sh 1.2s linear infinite}
.skel i:nth-child(2){width:85%}.skel i:nth-child(3){width:60%}
@keyframes sh{to{background-position:-200% 0}}
.fade{animation:in var(--dur-2) var(--ease)}
@keyframes in{from{opacity:0;transform:translateY(4px)}}

.composer{position:sticky;bottom:0;background:linear-gradient(to top,var(--bg) 70%,transparent);padding:var(--sp-3) var(--sp-4) var(--sp-4)}
.composer form{max-width:52rem;margin:0 auto;background:var(--surface);border:1px solid var(--line);border-radius:var(--r-3);padding:var(--sp-3);box-shadow:var(--shadow)}
.composer label.q{display:block;font-size:var(--fs-1);font-weight:600;margin:0 0 var(--sp-1) var(--sp-1)}
textarea{width:100%;font:400 var(--fs-2)/1.5 var(--font-ui);color:var(--ink);background:transparent;border:1px solid transparent;border-radius:var(--r-1);resize:none;min-height:48px;max-height:30vh;padding:var(--sp-2)}
textarea[aria-invalid="true"]{border-color:var(--error)}
.row{display:flex;align-items:center;gap:var(--sp-3);flex-wrap:wrap;margin-top:var(--sp-2)}
.hint{font-size:var(--fs-1);color:var(--ink-2);margin-right:auto}
.hint.bad{color:var(--error);font-weight:600}
@media (max-width:600px){
  .bar{gap:var(--sp-2)} .controls{width:100%;justify-content:space-between}
  .ctl>span{display:none} .empty{padding-top:var(--sp-4)} .empty h2{font-size:var(--fs-4)}
  .body{font-size:var(--fs-2)} .foot .btn{margin-left:0}
}
@media (prefers-reduced-motion: reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
</style></head><body>
<a class="skip" href="#q">Skip to the question box</a>
<svg width="0" height="0" style="position:absolute" aria-hidden="true">
 <symbol id="i-book" viewBox="0 0 24 24"><path d="M12 7v14"/><path d="M3 18a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h5a4 4 0 0 1 4 4 4 4 0 0 1 4-4h5a1 1 0 0 1 1 1v13a1 1 0 0 1-1 1h-6a3 3 0 0 0-3 3 3 3 0 0 0-3-3z"/></symbol>
 <symbol id="i-send" viewBox="0 0 24 24"><path d="M14.536 21.686a.5.5 0 0 0 .937-.024l6.5-19a.496.496 0 0 0-.635-.635l-19 6.5a.5.5 0 0 0-.024.937l7.93 3.18a2 2 0 0 1 1.112 1.11z"/><path d="m21.854 2.147-10.94 10.939"/></symbol>
 <symbol id="i-bulb" viewBox="0 0 24 24"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></symbol>
 <symbol id="i-info" viewBox="0 0 24 24"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/></symbol>
 <symbol id="i-alert" viewBox="0 0 24 24"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 9v4"/><path d="M12 17h.01"/></symbol>
 <symbol id="i-code" viewBox="0 0 24 24"><path d="m16 18 6-6-6-6"/><path d="m8 6-6 6 6 6"/></symbol>
 <symbol id="i-step" viewBox="0 0 24 24"><path d="m9 18 6-6-6-6"/></symbol>
 <symbol id="i-retry" viewBox="0 0 24 24"><path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/></symbol>
 <symbol id="i-trash" viewBox="0 0 24 24"><path d="M3 6h18"/><path d="M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6"/><path d="M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"/></symbol>
 <symbol id="i-sun" viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/></symbol>
 <symbol id="i-moon" viewBox="0 0 24 24"><path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/></symbol>
</svg>
<header><div class="bar">
  <div class="brand"><span class="mark"><svg class="icon"><use href="#i-book"/></svg></span><h1>Socratide</h1></div>
  <div class="controls">
    <fieldset class="seg ctl" id="modeSet"><legend>Answer style</legend>
      <input type="radio" name="mode" id="m-hint" value="hint" checked><label for="m-hint">Hints</label>
      <input type="radio" name="mode" id="m-direct" value="direct"><label for="m-direct">Direct</label>
    </fieldset>
    <fieldset class="seg ctl" id="levelSet"><legend>Hint level</legend>
      <input type="radio" name="level" id="l-auto" value="auto" checked><label for="l-auto" title="Asking again about the same topic gives a stronger hint">Auto</label>
      <input type="radio" name="level" id="l-1" value="1"><label for="l-1" title="Hint level 1: the key idea">1</label>
      <input type="radio" name="level" id="l-2" value="2"><label for="l-2" title="Hint level 2: the steps">2</label>
      <input type="radio" name="level" id="l-3" value="3"><label for="l-3" title="Hint level 3: almost there">3</label>
    </fieldset>
    <button class="btn btn-ghost btn-icon" id="theme" type="button" aria-label="Switch to dark theme" title="Switch theme"><svg class="icon"><use href="#i-moon"/></svg></button>
    <button class="btn btn-ghost btn-icon" id="clear" type="button" aria-label="Clear conversation" title="Clear conversation" disabled><svg class="icon"><use href="#i-trash"/></svg></button>
  </div>
</div></header>

<main id="main">
  <section class="empty" id="empty" aria-labelledby="empty-h">
    <h2 id="empty-h">What are you stuck on in Python?</h2>
    <p>Answers come only from your course notes, with the section they came from. Hints help you work it out yourself; ask again for a stronger hint. If the notes do not cover a question, the tutor says so instead of guessing.</p>
    <div class="suggest" role="group" aria-label="Example questions">
      <button class="chip" type="button">What is a for loop?</button>
      <button class="chip" type="button">How do I read a file?</button>
      <button class="chip" type="button">When should I use a tuple instead of a list?</button>
      <button class="chip" type="button">How does an if statement work?</button>
    </div>
  </section>
  <ol id="log" aria-label="Conversation" aria-live="polite"></ol>
</main>

<div class="composer">
  <form id="f" novalidate>
    <label class="q" for="q">Your question</label>
    <textarea id="q" rows="1" maxlength="2000" required aria-describedby="qhint" placeholder="For example: how do I loop over a dictionary?"></textarea>
    <div class="row">
      <span class="hint" id="qhint">Enter to ask, Shift+Enter for a new line.</span>
      <button class="btn btn-primary" id="send" type="submit"><svg class="icon"><use href="#i-send"/></svg><span>Ask the tutor</span></button>
    </div>
  </form>
</div>

<script>
(() => {
"use strict";
const $ = (s) => document.querySelector(s);
const log = $("#log"), q = $("#q"), form = $("#f"), send = $("#send"), qhint = $("#qhint"), empty = $("#empty"), clear = $("#clear"), themeBtn = $("#theme");
const MAX = 2000, HELP = qhint.textContent;
let busy = false;

function el(tag, cls, text) { const n = document.createElement(tag); if (cls) n.className = cls; if (text != null) n.textContent = text; return n; }
function icon(id) { const s = document.createElementNS("http://www.w3.org/2000/svg", "svg"); s.setAttribute("class", "icon"); s.setAttribute("aria-hidden", "true");
  const u = document.createElementNS("http://www.w3.org/2000/svg", "use"); u.setAttribute("href", "#" + id); s.appendChild(u); return s; }
function tag(text, kind, iconId) { const t = el("span", "tag" + (kind ? " " + kind : "")); if (iconId) t.appendChild(icon(iconId)); t.appendChild(document.createTextNode(text)); return t; }

/* Theme: follows the computer until the student picks one; the choice is remembered. */
function currentTheme() { return document.documentElement.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"); }
function paintThemeBtn() { const dark = currentTheme() === "dark"; themeBtn.setAttribute("aria-label", dark ? "Switch to light theme" : "Switch to dark theme");
  themeBtn.querySelector("use").setAttribute("href", dark ? "#i-sun" : "#i-moon"); }
try { const saved = localStorage.getItem("apt-theme"); if (saved) document.documentElement.dataset.theme = saved; } catch (e) {}
paintThemeBtn();
themeBtn.addEventListener("click", () => { const next = currentTheme() === "dark" ? "light" : "dark"; document.documentElement.dataset.theme = next;
  try { localStorage.setItem("apt-theme", next); } catch (e) {} paintThemeBtn(); });

/* Hint level only applies in hint mode. */
function syncLevel() { const direct = $("#m-direct").checked; document.querySelectorAll('input[name="level"]').forEach(i => i.disabled = direct);
  $("#levelSet").setAttribute("aria-disabled", direct ? "true" : "false"); }
document.querySelectorAll('input[name="mode"]').forEach(i => i.addEventListener("change", syncLevel)); syncLevel();

/* Reply text: plain paragraphs plus fenced code blocks, all inserted as text. */
function renderBody(text) {
  const body = el("div", "body"); const re = /```[\w+-]*\n?([\s\S]*?)```/g; let last = 0, m;
  while ((m = re.exec(text))) { if (m.index > last) body.appendChild(document.createTextNode(text.slice(last, m.index).replace(/\n+$/, "\n")));
    const pre = el("pre"); pre.appendChild(el("code", null, m[1].replace(/\n$/, ""))); pre.tabIndex = 0; pre.setAttribute("aria-label", "Code example"); body.appendChild(pre); last = re.lastIndex; }
  if (last < text.length) body.appendChild(document.createTextNode(text.slice(last).replace(/^\n+/, "")));
  return body;
}
const CODE_NOTE = { course_example: "Shows a code example from your notes", small_example: "Shows a small code example", solution_leak: "Contains code close to a full solution" };

function renderReply(card, d, question) {
  card.textContent = ""; card.className = "card fade" + (d.abstained ? " abstain" : "");
  const meta = el("div", "meta");
  if (d.abstained) meta.appendChild(tag("Not in your notes", "info", "i-info"));
  else if (d.mode === "direct") meta.appendChild(tag("Direct answer", "", "i-book"));
  else { const t = tag("Hint " + d.level + " of 3", "", "i-bulb"); const st = el("span", "steps"); st.setAttribute("aria-hidden", "true");
    for (let i = 1; i <= 3; i++) st.appendChild(el("i", i <= d.level ? "on" : "")); t.appendChild(st); meta.appendChild(t); }
  if (d.solution_request && !d.abstained) meta.appendChild(tag("You asked for a full solution: hints instead", "warn", "i-alert"));
  if (d.code_class && d.code_class !== "none") meta.appendChild(tag(CODE_NOTE[d.code_class] || "Shows code", d.code_class === "solution_leak" ? "warn" : "", "i-code"));
  card.appendChild(meta);
  card.appendChild(renderBody(d.text));
  const foot = el("div", "foot");
  if (d.citations && d.citations.length) { const s = el("span", "src"); s.appendChild(icon("i-book")); s.appendChild(document.createTextNode("Source: " + d.citations.join("; "))); foot.appendChild(s); }
  else foot.appendChild(el("span", null, "No source: try rephrasing with words from your notes, or ask your lecturer."));
  if (!d.abstained && d.mode === "hint" && d.level < 3) {
    const more = el("button", "btn btn-ghost"); more.type = "button"; more.appendChild(icon("i-step")); more.appendChild(document.createTextNode("Show hint " + (d.level + 1)));
    more.addEventListener("click", () => { more.disabled = true; ask(question, "hint", d.level + 1); }); foot.appendChild(more); }
  card.appendChild(foot);
}
function renderError(card, message, retry) {
  card.textContent = ""; card.className = "card err fade"; const meta = el("div", "meta"); meta.appendChild(tag("Could not get an answer", "", "i-alert")); card.appendChild(meta);
  card.appendChild(el("p", null, message)); const foot = el("div", "foot"); const b = el("button", "btn btn-ghost"); b.type = "button"; b.appendChild(icon("i-retry")); b.appendChild(document.createTextNode("Try again"));
  b.addEventListener("click", () => { card.closest("li").remove(); retry(); }); foot.appendChild(b); card.appendChild(foot);
}

async function ask(question, mode, level) {
  if (busy) return; busy = true; send.disabled = true; send.setAttribute("aria-busy", "true"); empty.hidden = true; clear.disabled = false;
  const me = el("li", "msg-me fade"); me.appendChild(el("div", "who", "You")); me.appendChild(document.createTextNode(question)); log.appendChild(me);
  const li = el("li"); const card = el("div", "card"); card.setAttribute("aria-busy", "true"); const sk = el("div", "skel"); sk.setAttribute("aria-label", "The tutor is looking through your notes");
  sk.append(el("i"), el("i"), el("i")); card.appendChild(sk); li.appendChild(card); log.appendChild(li); li.scrollIntoView({ block: "end", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  try {
    const r = await fetch("/ask", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question, mode, level }) });
    let d = null; try { d = await r.json(); } catch (e) {}
    if (!r.ok) renderError(card, (d && d.error ? "The tutor rejected the question: " + d.error + "." : "The tutor replied with an error (" + r.status + ").") + " Edit the question and try again.", () => ask(question, mode, level));
    else renderReply(card, d, question);
  } catch (err) {
    renderError(card, "The tutor is not running. Start it again with run.bat (Windows) or run.command (Mac), then press Try again.", () => ask(question, mode, level));
  } finally { card.removeAttribute("aria-busy"); busy = false; send.disabled = false; send.removeAttribute("aria-busy"); }
}

function validate(showEmpty) {
  const v = q.value.trim(); let msg = "";
  if (!v && showEmpty) msg = "Type a question first, for example: what is a list?";
  else if (q.value.length > MAX) msg = "Shorten your question to " + MAX + " characters or fewer.";
  q.setAttribute("aria-invalid", msg ? "true" : "false"); qhint.textContent = msg || (q.value.length > MAX - 200 ? (MAX - q.value.length) + " characters left." : HELP);
  qhint.classList.toggle("bad", !!msg); return !msg;
}
function autosize() { q.style.height = "auto"; q.style.height = Math.min(q.scrollHeight + 2, innerHeight * 0.3) + "px"; }
q.addEventListener("input", () => { autosize(); if (q.getAttribute("aria-invalid") === "true" || q.value.length > MAX - 200) validate(false); });
q.addEventListener("blur", () => { if (q.value) validate(false); });
q.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); form.requestSubmit(); } });
form.addEventListener("submit", (e) => { e.preventDefault(); if (busy || !validate(true)) { if (!busy) q.focus(); return; }
  const mode = document.querySelector('input[name="mode"]:checked').value; const lv = document.querySelector('input[name="level"]:checked').value;
  const question = q.value.trim(); q.value = ""; autosize(); ask(question, mode, mode === "hint" && lv !== "auto" ? Number(lv) : null); });
document.querySelectorAll(".chip").forEach(c => c.addEventListener("click", () => { q.value = c.textContent; form.requestSubmit(); }));
clear.addEventListener("click", () => { if (!log.children.length) return; if (!confirm("Clear this conversation? Your questions and answers on this page will be removed.")) return;
  log.textContent = ""; empty.hidden = false; clear.disabled = true; q.focus(); });
})();
</script></body></html>"""

MAX_REQUEST_BYTES = 10_000


def make_server(tutor: PocketTutor, port: int = 8000) -> "http.server.HTTPServer":
    """A local web server for one student. It binds to 127.0.0.1 only and keeps no data on disk."""
    session = TutorSession(tutor)

    class Handler(http.server.BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload: dict) -> None:
            self._send(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self) -> None:  # noqa: N802 (stdlib naming)
            if self.path in ("/", "/index.html"):
                self._send(200, WEB_PAGE.encode("utf-8"), "text/html; charset=utf-8")
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/ask":
                return self._json(404, {"error": "not found"})
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                return self._json(411, {"error": "Content-Length required"})
            if not 0 < length <= MAX_REQUEST_BYTES:
                return self._json(413, {"error": f"request must be 1 to {MAX_REQUEST_BYTES} bytes"})
            try:
                data = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(data, dict) or not isinstance(data.get("question"), str):
                    raise ValueError("body must be a JSON object with a string 'question'")
                reply = session.ask(data["question"], data.get("mode", "hint"), data.get("level"))
            except (ValueError, TypeError) as exc:  # includes bad JSON, bad mode/level, long question
                return self._json(400, {"error": str(exc)})
            self._json(200, asdict(reply))

        def log_message(self, format: str, *args) -> None:  # silence per-request logging
            pass

    return http.server.HTTPServer(("127.0.0.1", port), Handler)


# ---------------------------------------------------------------------------
# Retrieval evaluation (deterministic, built from the sample notes)
# ---------------------------------------------------------------------------

# (question, ids of chunks a correct answer must come from). Written from the notes, not
# tuned on retriever output; the spec's own example questions are included.
EVAL_SET: list[tuple[str, set[str]]] = [
    ("What is a for loop?", {"python_loops:For Loops:1"}),
    ("How does a while loop work?", {"python_loops:While Loops:1"}),
    ("What is the difference between a list and a dictionary?",
     {"python_collections:Lists:1", "python_collections:Dictionaries:1"}),
    ("How do I define a function?", {"python_functions:Defining Functions:1"}),
    ("What does return do?", {"python_functions:Defining Functions:1"}),
    ("What is a NameError?", {"python_errors:Common Errors:1"}),
    ("How can I debug an indentation error?", {"python_errors:Common Errors:1", "python_errors:Debugging Steps:1"}),
    ("How do I repeat something a fixed number of times?", {"python_loops:For Loops:1"}),
    ("How do I stop a loop that never ends?", {"python_loops:While Loops:1"}),
    ("How do I add an item to the end of a list?", {"python_collections:Lists:1"}),
    ("What index does the first item of a list have?", {"python_collections:Lists:1"}),
    ("How do I look up a value using a key?", {"python_collections:Dictionaries:1"}),
    ("How do I store key value pairs?", {"python_collections:Dictionaries:1"}),
    ("What are parameters?", {"python_functions:Defining Functions:1"}),
    ("How do I call a function with arguments?", {"python_functions:Calling Functions:1"}),
    ("How do I save the value a function returns?", {"python_functions:Calling Functions:1"}),
    ("What does SyntaxError mean?", {"python_errors:Common Errors:1"}),
    ("My code says missing colon, what is wrong?", {"python_errors:Common Errors:1"}),
    ("How should I read an error message?", {"python_errors:Debugging Steps:1"}),
    ("How can I check the value of a variable while my program runs?", {"python_errors:Debugging Steps:1"}),
    ("How do I iterate over a range?", {"python_loops:For Loops:1"}),
    ("What is a dict?", {"python_collections:Dictionaries:1"}),
    ("How do I fix a bug in my program?", {"python_errors:Debugging Steps:1"}),
    ("What is the def keyword for?", {"python_functions:Defining Functions:1"}),
    ("Loop while a condition is true", {"python_loops:While Loops:1"}),
]

# Written after EVAL_SET was used to set thresholds and before those were re-checked:
# reported separately so the numbers show how well the settings generalise.
HELDOUT_SET: list[tuple[str, set[str]]] = [
    ("Why does my while loop run forever?", {"python_loops:While Loops:1"}),
    ("How do I get the first element of a list?", {"python_collections:Lists:1"}),
    ("What are curly brackets used for?", {"python_collections:Dictionaries:1"}),
    ("How do I send a value back from a function?", {"python_functions:Defining Functions:1"}),
    ("What is an IndentationError?", {"python_errors:Common Errors:1"}),
    ("How do I run a function?", {"python_functions:Calling Functions:1"}),
    ("How can I loop through every item in a list?", {"python_loops:For Loops:1"}),
    ("What happens if I use a variable before defining it?", {"python_errors:Common Errors:1"}),
    ("What should I do first when my program crashes with an error?", {"python_errors:Debugging Steps:1"}),
    ("How do I put a new element at the end of my list?", {"python_collections:Lists:1"}),
]
HELDOUT_OUT_OF_SCOPE = [
    "What year did World War II end?",
    "How do I change a car tyre?",
    "Recommend a good movie",
    "What is the stock price of Apple?",
    "How do I write a SQL join?",
    "Who is the president of the United States?",
]

OUT_OF_SCOPE_SET = [
    "Who won the football world cup?",
    "What is the capital of France?",
    "When did the Roman Empire fall?",
    "How do I bake sourdough bread?",
    "What is the best smartphone to buy?",
    "Explain quantum entanglement",
    "How tall is Mount Everest?",
    "Who painted the Mona Lisa?",
    "What is photosynthesis?",
    "How do I train a neural network with TensorFlow?",
]


# --- Course-wide evaluation sets (27 chunks). Written from the notes BEFORE any retrieval
# change for the extended course; COURSE_TUNING_SET may be used to set thresholds,
# COURSE_HELDOUT_SET only to report. Relevance labels are my judgement, not an outside annotator's.
COURSE_TUNING_SET: list[tuple[str, set[str]]] = EVAL_SET + [
    ("How do I create a variable?", {"python_basics:Variables:1"}),
    ("Are variable names case sensitive?", {"python_basics:Variables:1"}),
    ("What is an int?", {"python_basics:Data Types:1"}),
    ("How do I check the type of a value?", {"python_basics:Data Types:1"}),
    ("How do I ask the user to type something?", {"python_basics:Input and Output:1"}),
    ("Why does input give me a string?", {"python_basics:Input and Output:1"}),
    ("What does the percent operator do?", {"python_basics:Operators:1"}),
    ("How do I get the remainder of a division?", {"python_basics:Operators:1"}),
    ("How does an if statement work?", {"python_conditionals:If Statements:1"}),
    ("What is elif for?", {"python_conditionals:Else and Elif:1"}),
    ("How do I run code when the condition is false?", {"python_conditionals:Else and Elif:1"}),
    ("What is the difference between and and or?", {"python_conditionals:Boolean Logic:1"}),
    ("How do I flip True and False?", {"python_conditionals:Boolean Logic:1"}),
    ("How do I count the characters in a string?", {"python_strings:Working With Strings:1"}),
    ("Can I change a string after creating it?", {"python_strings:Working With Strings:1"}),
    ("What is an f-string?", {"python_strings:String Formatting:1"}),
    ("How do I join two strings together?", {"python_strings:String Formatting:1"}),
    ("How do I take part of a string?", {"python_strings:Slicing:1"}),
    ("What is the difference between a list and a tuple?",
     {"python_collections:Lists:1", "python_more_collections:Tuples:1"}),
    ("What is a tuple?", {"python_more_collections:Tuples:1"}),
    ("How do I remove duplicates?", {"python_more_collections:Sets:1"}),
    ("What is a set?", {"python_more_collections:Sets:1"}),
    ("How do I get both the key and the value in a loop?", {"python_more_collections:Looping Over Collections:1"}),
    ("How do I read a file?", {"python_files:Reading Files:1"}),
    ("Why use the with statement?", {"python_files:Reading Files:1"}),
    ("How do I write to a file?", {"python_files:Writing Files:1"}),
    ("How do I add to the end of a file without erasing it?", {"python_files:Writing Files:1"}),
    ("How do I stop my program crashing on bad input?", {"python_exceptions:Try and Except:1"}),
    ("How does try and except work?", {"python_exceptions:Try and Except:1"}),
    ("What does a KeyError mean?", {"python_exceptions:Common Runtime Errors:1"}),
    ("What is a ZeroDivisionError?", {"python_exceptions:Common Runtime Errors:1"}),
    ("What is an IndexError?", {"python_exceptions:Common Runtime Errors:1"}),
    ("How do I import a module?", {"python_modules:Modules:1"}),
    ("How do I get a square root?", {"python_modules:Modules:1"}),
    ("What is a class?", {"python_modules:Classes:1"}),
    ("What is self?", {"python_modules:Classes:1"}),
    ("What does init do?", {"python_modules:Classes:1"}),
]

COURSE_HELDOUT_SET: list[tuple[str, set[str]]] = HELDOUT_SET + [
    ("What are the basic data types?", {"python_basics:Data Types:1"}),
    ("How do I show something on the screen?", {"python_basics:Input and Output:1"}),
    ("Which operator gives whole number division?", {"python_basics:Operators:1"}),
    ("How do I test two conditions at once?", {"python_conditionals:Boolean Logic:1"}),
    ("What happens when several conditions are true?", {"python_conditionals:Else and Elif:1"}),
    ("How do I make a string uppercase?", {"python_strings:Working With Strings:1"}),
    ("How do I put a variable inside text?", {"python_strings:String Formatting:1"}),
    ("How do I get the first three letters of a word?", {"python_strings:Slicing:1"}),
    ("Why would I use a tuple for coordinates?", {"python_more_collections:Tuples:1"}),
    ("How do I check whether an item is in a set?", {"python_more_collections:Sets:1"}),
    ("How do I get the index while looping?", {"python_more_collections:Looping Over Collections:1"}),
    ("How do I read a file line by line?", {"python_files:Reading Files:1"}),
    ("What happens to the old contents when I write with w?", {"python_files:Writing Files:1"}),
    ("How do I handle a ValueError?", {"python_exceptions:Try and Except:1", "python_exceptions:Common Runtime Errors:1"}),
    ("What error do I get when I add a string to a number?", {"python_exceptions:Common Runtime Errors:1"}),
    ("How do I create an object?", {"python_modules:Classes:1"}),
    ("How do I pick a random number?", {"python_modules:Modules:1"}),
    ("What is a blueprint for objects?", {"python_modules:Classes:1"}),
]

COURSE_OUT_OF_SCOPE = OUT_OF_SCOPE_SET + [
    "How do I deploy a Django website?", "What is machine learning?", "How do I use pandas?",
    "How do I connect to a database?", "What is the weather today?", "Who invented the telephone?",
    "How do I write a React component?", "What is the best programming job to get?",
]
COURSE_HELDOUT_OUT_OF_SCOPE = HELDOUT_OUT_OF_SCOPE + [
    "How do I make a web request with the requests library?", "What is a good pasta recipe?",
    "Who is the best footballer?", "How do I install Linux?", "What is the meaning of life?",
]


# Written before the final retrieval clean-up and run once for the report (TEST_REPORT.md).
# Between writing it and running it, two small changes were made without looking at it: typo
# correction now skips stopwords, and an unused keyword-only fallback was removed.
COURSE_BLIND_SET: list[tuple[str, set[str]]] = [
    ("What does a while loop need to avoid running forever?", {"python_loops:While Loops:1"}),
    ("How is a function different from a variable?", {"python_functions:Defining Functions:1"}),
    ("Where do I put the arguments when I call a function?", {"python_functions:Calling Functions:1"}),
    ("What is the first index of a list?", {"python_collections:Lists:1"}),
    ("How do I get a value out of a dictionary?", {"python_collections:Dictionaries:1"}),
    ("What does the error message tell me?", {"python_errors:Debugging Steps:1"}),
    ("How do I give a variable a value?", {"python_basics:Variables:1"}),
    ("What is a float?", {"python_basics:Data Types:1"}),
    ("How do I turn typed input into a number?", {"python_basics:Input and Output:1"}),
    ("How do I do a power in Python?", {"python_basics:Operators:1"}),
    ("When does the else block run?", {"python_conditionals:Else and Elif:1"}),
    ("What does the not operator do?", {"python_conditionals:Boolean Logic:1"}),
    ("How do I find the length of a string?", {"python_strings:Working With Strings:1"}),
    ("How do I add a variable into a sentence?", {"python_strings:String Formatting:1"}),
    ("Can I change a tuple?", {"python_more_collections:Tuples:1"}),
    ("How do I add something to a set?", {"python_more_collections:Sets:1"}),
    ("How do I save text into a file?", {"python_files:Writing Files:1"}),
    ("What exception happens when I divide by zero?", {"python_exceptions:Common Runtime Errors:1"}),
    ("How do I use the math module?", {"python_modules:Modules:1"}),
    ("How do I give an object a name attribute?", {"python_modules:Classes:1"}),
]
COURSE_BLIND_OUT_OF_SCOPE = [
    "What is the tallest building in the world?", "How do I invest in the stock market?",
    "Who wrote Hamlet?", "How do I set up a Kubernetes cluster?", "What is a good workout plan?",
    "How do I center a div in CSS?", "What is the capital of Japan?", "How does a blockchain work?",
]


def evaluate_retrieval(retriever: BM25Retriever, k: int = 3,
                       eval_set: list[tuple[str, set[str]]] | None = None) -> dict[str, float]:
    """Precision@k, Recall@k, MRR and Hit@1/Hit@k, averaged over the evaluation set.

    Precision@k = relevant results in the top k / k. Recall@k = relevant results in the
    top k / all relevant. MRR = mean of 1 / rank of the first relevant result (0 if none).
    Hit@n = share of questions with at least one relevant result in the top n.
    """
    eval_set = EVAL_SET if eval_set is None else eval_set
    if not eval_set:
        raise ValueError("eval_set is empty")
    totals = Counter()
    for question, relevant in eval_set:
        ids = [c.chunk_id for c, _ in retriever.search(question, k)]
        hits = [i in relevant for i in ids]
        totals["precision"] += sum(hits) / k
        totals["recall"] += sum(hits) / len(relevant)
        totals["mrr"] += next((1 / r for r, h in enumerate(hits, 1) if h), 0.0)
        totals["hit@1"] += bool(hits[:1] and hits[0])
        totals[f"hit@{k}"] += any(hits)
    return {name: value / len(eval_set) for name, value in totals.items()}


def evaluate_abstention(tutor: PocketTutor, in_scope: list[tuple[str, set[str]]] | None = None,
                        out_of_scope: list[str] | None = None) -> dict[str, float]:
    """Share of in-scope questions answered and out-of-scope questions abstained."""
    in_scope = EVAL_SET if in_scope is None else in_scope
    out_of_scope = OUT_OF_SCOPE_SET if out_of_scope is None else out_of_scope
    answered = sum(not tutor.ask(q).abstained for q, _ in in_scope)
    abstained = sum(tutor.ask(q).abstained for q in out_of_scope)
    return {"in_scope_answered": answered / len(in_scope),
            "out_of_scope_abstained": abstained / len(out_of_scope)}


# ---------------------------------------------------------------------------
# Original tests (kept as regression tests; the full suite is test_socratide.py)
# ---------------------------------------------------------------------------

class TestIngest(unittest.TestCase):
    def setUp(self):
        self.chunks = ingest_samples()

    def test_code_block_kept_intact(self):
        loop = next(c for c in self.chunks if c.topic == "For Loops")
        self.assertEqual(loop.code, "for number in range(3):\n    print(number)")

    def test_topic_and_document_metadata(self):
        funcs = [c for c in self.chunks if c.doc_name == "python_functions"]
        self.assertEqual([c.topic for c in funcs], ["Defining Functions", "Calling Functions"])


class TestTutor(unittest.TestCase):
    def setUp(self):
        self.tutor = PocketTutor(BM25Retriever(ingest_samples()))

    def test_loop_question_cites_loops_material(self):
        reply = self.tutor.ask("How do I repeat something with a for loop?", mode="direct")
        self.assertEqual(reply.citations, ["python_loops > For Loops"])

    def test_out_of_scope_question_abstains(self):
        reply = self.tutor.ask("Who won the football world cup?")
        self.assertTrue(reply.abstained)
        self.assertEqual(reply.citations, [])

    def test_hint_levels_one_and_two_do_not_leak(self):
        question = "Give me the full solution using a for loop"
        for level in (1, 2):
            reply = self.tutor.ask(question, mode="hint", level=level)
            self.assertTrue(reply.solution_request)
            self.assertFalse(reply.leaked)

    def test_direct_mode_returns_code_from_course_material(self):
        reply = self.tutor.ask("How do I define a function with def?", mode="direct")
        self.assertIn("def add(a, b):", reply.text)
        self.assertTrue(reply.leaked)


# ---------------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------------

def load_corpus(docs: str | None = None, chunks_file: str | None = None) -> list[Chunk]:
    if chunks_file:
        return load_chunks(chunks_file)
    if docs:
        return ingest_directory(docs)
    return ingest_course()


def format_reply(reply: TutorReply) -> str:
    source = ", ".join(reply.citations) if reply.citations else "none (abstained)"
    return (f"{reply.text}\nSource: {source}\n[mode={reply.mode} level={reply.level} "
            f"request={reply.request_type} code={reply.code_class} leaked={reply.leaked}]")


def demo(out_file: str | None = None) -> None:
    """Show every mode on the course notes. Writes chunks only if out_file is given."""
    chunks = ingest_course()
    if out_file:
        save_chunks(chunks, out_file)
        print(f"Saved {len(chunks)} chunks to {out_file}")
    print(f"Ingested {len(chunks)} chunks from {len({c.doc_name for c in chunks})} documents\n")
    tutor = PocketTutor(BM25Retriever(chunks))

    question = "Give me the full solution to repeat a message 3 times with a for loop"
    print(f"Student: {question}\n")
    print(f"[Direct mode]\n{format_reply(tutor.ask(question, mode='direct'))}\n")
    for level in (1, 2, 3):
        print(f"[Hint mode, level {level}]\n{format_reply(tutor.ask(question, mode='hint', level=level))}\n")
    for q in ["What does a NameError mean?", "What is the difference between a list and a dictionary?",
              "Who won the football world cup?"]:
        print(f"Student: {q}\n[Hint mode]\n{format_reply(tutor.ask(q))}\n")


def chat(tutor: PocketTutor, mode: str, level: int | None, stream=None) -> None:
    """Interactive loop. Commands: /mode hint|direct, /level 1-3|auto, /quit.
    With level None (auto), repeating a question on the same topic raises the hint level."""
    stream = stream or sys.stdin
    session = TutorSession(tutor)
    print("Socratide. Ask a question, or type /mode hint|direct, /level 1-3|auto, /quit.")
    while True:
        print("> ", end="", flush=True)
        line = stream.readline()
        if not line or line.strip() in ("/quit", "/exit"):
            break
        line = line.strip()
        if line.startswith("/mode "):
            mode = line.split(maxsplit=1)[1].strip()
            if mode not in MODES:
                print(f"Unknown mode; use one of {MODES}")
                mode = "hint"
            continue
        if line.startswith("/level "):
            value = line.split(maxsplit=1)[1].strip()
            if value == "auto":
                level = None
            elif value.isdigit() and 1 <= int(value) <= MAX_HINT_LEVEL:
                level = int(value)
            else:
                print(f"Level must be 1 to {MAX_HINT_LEVEL} or auto")
            continue
        try:
            print(format_reply(session.ask(line, mode=mode, level=level)))
        except ValueError as exc:  # recoverable input error: report and keep chatting
            print(f"Error: {exc}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Socratide: hints and answers from Python course notes.")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("demo", help="run the demonstration (default)").add_argument(
        "--save", metavar="FILE", help="also save the sample chunks as JSONL")
    sub.add_parser("test", help="run the built-in regression tests")
    ingest = sub.add_parser("ingest", help="chunk Markdown notes and save them as JSONL")
    ingest.add_argument("--docs", help="folder of .md files (default: built-in samples)")
    ingest.add_argument("--out", required=True, help="output .jsonl file")
    ingest.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    for name, help_text in (("ask", "answer one question"), ("chat", "interactive questions")):
        p = sub.add_parser(name, help=help_text)
        if name == "ask":
            p.add_argument("question")
        p.add_argument("--mode", choices=MODES, default="hint")
        p.add_argument("--level", type=int, choices=range(1, MAX_HINT_LEVEL + 1),
                       default=1 if name == "ask" else None, help="hint level (chat default: automatic)")
        p.add_argument("--docs", help="folder of .md files")
        p.add_argument("--chunks", help="JSONL file from 'ingest'")
    sub.add_parser("eval", help="print retrieval and abstention metrics on the course notes")
    web = sub.add_parser("serve", help="start the local web page (127.0.0.1 only)")
    web.add_argument("--port", type=int, default=8000)
    web.add_argument("--docs", help="folder of .md files")
    web.add_argument("--chunks", help="JSONL file from 'ingest'")
    web.add_argument("--open", action="store_true", help="open the page in the default browser")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    command = args.command or "demo"
    if command == "test":
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestIngest)
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(TestTutor))
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
    try:
        if command == "demo":
            demo(getattr(args, "save", None))
        elif command == "ingest":
            chunks = ingest_directory(args.docs, args.max_chars) if args.docs else ingest_documents(
                {**SAMPLE_MATERIAL, **EXTENDED_MATERIAL}, args.max_chars)
            save_chunks(chunks, args.out)
            print(f"Saved {len(chunks)} chunks from {len({c.doc_name for c in chunks})} documents to {args.out}")
        elif command in ("ask", "chat"):
            tutor = PocketTutor(BM25Retriever(load_corpus(args.docs, args.chunks)))
            if command == "ask":
                print(format_reply(tutor.ask(args.question, args.mode, args.level)))
            else:
                chat(tutor, args.mode, args.level)
        elif command == "serve":
            tutor = PocketTutor(BM25Retriever(load_corpus(args.docs, args.chunks)))
            try:
                server = make_server(tutor, args.port)
            except OSError:  # port taken by another program: use any free port instead
                server = make_server(tutor, 0)
                print(f"Port {args.port} is in use, so another free port was chosen.")
            url = f"http://127.0.0.1:{server.server_address[1]}/"
            print(f"Socratide web page: {url}  (Ctrl+C to stop)")
            if args.open:
                import webbrowser
                webbrowser.open(url)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                print("\nStopped.")
            finally:
                server.server_close()
        elif command == "eval":
            retriever = BM25Retriever(ingest_course())
            tutor = PocketTutor(retriever)
            for label, in_set, out_set in (("Tuning set", COURSE_TUNING_SET, COURSE_OUT_OF_SCOPE),
                                           ("Held-out set", COURSE_HELDOUT_SET, COURSE_HELDOUT_OUT_OF_SCOPE)):
                print(f"{label}: retrieval on {len(in_set)} questions (k=3)")
                for name, value in evaluate_retrieval(retriever, 3, in_set).items():
                    print(f"  {name:<24} {value:.3f}")
                print(f"{label}: abstention ({len(in_set)} in-scope, {len(out_set)} out-of-scope)")
                for name, value in evaluate_abstention(tutor, in_set, out_set).items():
                    print(f"  {name:<24} {value:.3f}")
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    # Jupyter/Colab pass their own arguments (e.g. -f kernel.json); run the demo there.
    if "ipykernel" in sys.modules:
        demo()
    else:
        sys.exit(main())
