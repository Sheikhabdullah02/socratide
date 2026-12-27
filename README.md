# Socratide: a Python tutor that gives hints before answers

A Python tutor that gives hints before answers. Ask about your notes and it starts with a nudge. Ask again and the hint gets stronger.

![The tutor giving a first hint about for loops](docs/screenshot.png)

## What makes it a tutor

- **Three levels of hint.** Each repeat question on a topic moves you up one level.
- **Always shows its source.** Every reply names the section of the notes it came from.
- **Admits what it doesn't know.** If the notes don't cover something, it says so instead of guessing.
- **Won't do your exercise.** Requests for full solutions get a hint.

It is one file with no dependencies, and nothing leaves your computer.

## Run it

You need Python 3.10 or later. On Windows, double-click `run.bat`. On a Mac, double-click `run.command`. Or use a terminal:

```bash
python socratide.py serve --open
```

To use your own Markdown notes:

```bash
python socratide.py ingest --docs my_notes --out chunks.jsonl
```

```bash
python socratide.py ask "What is a set?" --chunks chunks.jsonl
```

To run the 152 tests:

```bash
python -m unittest test_socratide
```

## Limits

It finds and rearranges what is in the notes; it doesn't write new explanations. The search matches keywords and corrects small typos, but doesn't understand meaning.

Built with AI assistance.
