"""Full test suite for socratide.py.

Run:  python -m unittest test_socratide -v
"""
import contextlib
import io
import json
import math
import os
import tempfile
import unittest
from pathlib import Path

import socratide as apt
from socratide import (
    BM25Retriever, Chunk, PocketTutor, TutorReply, chunk_markdown, classify_code, classify_request,
    extract_code, ingest_directory, ingest_documents, ingest_samples, is_solution_request,
    leaks_solution, load_chunks, outline_code, save_chunks, stem, tokenize, validate_chunks,
)
# The original tests, run unchanged as regression tests.
from socratide import TestIngest as OriginalTestIngest  # noqa: F401
from socratide import TestTutor as OriginalTestTutor  # noqa: F401

FENCE = "```"


def md(*lines: str) -> str:
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 11.1 Ingestion
# ---------------------------------------------------------------------------

class TestMarkdownIngestion(unittest.TestCase):
    def test_h2_headings_become_topics(self):
        chunks = chunk_markdown(md("# Title", "## One", "a.", "## Two", "b."), "doc")
        self.assertEqual([c.topic for c in chunks], ["One", "Two"])

    def test_text_under_h1_only_uses_title_as_topic(self):
        chunks = chunk_markdown(md("# Loops Intro", "Loops repeat code."), "doc")
        self.assertEqual([(c.topic, c.text) for c in chunks], [("Loops Intro", "Loops repeat code.")])

    def test_missing_headings_use_doc_name(self):
        chunks = chunk_markdown("Just some notes about lists.", "notes")
        self.assertEqual(chunks[0].topic, "notes")
        self.assertEqual(chunks[0].text, "Just some notes about lists.")

    def test_nested_headings_keep_hierarchy(self):
        chunks = chunk_markdown(md("## Loops", "Intro.", "### Range", "Range text."), "doc")
        self.assertEqual([c.topic for c in chunks], ["Loops", "Loops > Range"])

    def test_closing_hashes_removed_from_heading(self):
        self.assertEqual(chunk_markdown(md("## Lists ##", "x."), "d")[0].topic, "Lists")

    def test_heading_without_space_is_text(self):
        chunks = chunk_markdown(md("## Real", "#notaheading here"), "d")
        self.assertEqual(len(chunks), 1)
        self.assertIn("#notaheading", chunks[0].text)

    def test_heading_inside_code_is_not_a_heading(self):
        chunks = chunk_markdown(md("## Comments", "Text.", FENCE + "python", "# a comment", "## also code",
                                   "x = 1", FENCE), "d")
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].code, "# a comment\n## also code\nx = 1")

    def test_multiple_documents(self):
        chunks = ingest_documents({"b": "## B\nbee.", "a": "## A\nay."})
        self.assertEqual([c.doc_name for c in chunks], ["a", "b"])

    def test_paragraph_boundaries_preserved(self):
        chunk = chunk_markdown(md("## T", "First para.", "", "Second para."), "d")[0]
        self.assertEqual(chunk.text, "First para.\n\nSecond para.")

    def test_markdown_line_breaks_preserved(self):
        chunk = chunk_markdown(md("## T", "- item one", "- item two"), "d")[0]
        self.assertEqual(chunk.text, "- item one\n- item two")

    def test_multiple_code_blocks_kept(self):
        chunk = chunk_markdown(md("## T", "Text.", FENCE, "a = 1", FENCE, FENCE, "b = 2", FENCE), "d")[0]
        self.assertEqual(chunk.code, "a = 1\n\nb = 2")

    def test_code_indentation_and_blank_lines_preserved(self):
        code = "def f():\n    x = 1\n\n    return x"
        chunk = chunk_markdown(md("## T", "Text.", FENCE + "python", code, FENCE), "d")[0]
        self.assertEqual(chunk.code, code)

    def test_code_stays_with_its_explanation(self):
        text = md("## T", "Para one " + "x" * 50 + ".", FENCE, "one = 1", FENCE,
                  "", "Para two " + "y" * 50 + ".", FENCE, "two = 2", FENCE)
        chunks = chunk_markdown(text, "d", max_chars=80)
        self.assertEqual([(c.text[:8], c.code) for c in chunks], [("Para one", "one = 1"), ("Para two", "two = 2")])

    def test_empty_section_produces_no_chunk(self):
        chunks = chunk_markdown(md("## Empty", "", "## Full", "x."), "d")
        self.assertEqual([c.topic for c in chunks], ["Full"])

    def test_empty_and_blank_documents(self):
        self.assertEqual(chunk_markdown("", "d"), [])
        self.assertEqual(chunk_markdown("  \n\n\t\n", "d"), [])

    def test_unclosed_fence_keeps_code(self):
        chunk = chunk_markdown(md("## T", "Text.", FENCE + "python", "x = 1", "y = 2"), "d")[0]
        self.assertEqual(chunk.code, "x = 1\ny = 2")

    def test_tilde_fence(self):
        self.assertEqual(chunk_markdown(md("## T", "~~~", "x = 1", "~~~"), "d")[0].code, "x = 1")

    def test_longer_fence_contains_shorter_fence(self):
        chunk = chunk_markdown(md("## T", "````markdown", FENCE, "inner", FENCE, "````"), "d")[0]
        self.assertEqual(chunk.code, f"{FENCE}\ninner\n{FENCE}")

    def test_fence_with_and_without_language(self):
        for opener in (FENCE, FENCE + "python", FENCE + " python3"):
            with self.subTest(opener=opener):
                self.assertEqual(chunk_markdown(md("## T", opener, "x = 1", FENCE), "d")[0].code, "x = 1")

    def test_empty_code_block_ignored(self):
        self.assertEqual(chunk_markdown(md("## T", "Text.", FENCE, FENCE), "d")[0].code, "")

    def test_unicode_preserved(self):
        chunk = chunk_markdown(md("## Café ☕", "Naïve résumé – ünïcode.", FENCE, "s = 'ü'", FENCE), "d")[0]
        self.assertEqual((chunk.topic, chunk.text, chunk.code), ("Café ☕", "Naïve résumé – ünïcode.", "s = 'ü'"))

    def test_malformed_markdown_does_not_crash(self):
        chunks = chunk_markdown(md("####### too many", "]]][[ **unclosed", "``", "## ", "text"), "d")
        self.assertTrue(chunks)
        self.assertEqual(validate_chunks(chunks), [])


class TestChunking(unittest.TestCase):
    def test_section_split_at_paragraphs_within_limit(self):
        paras = [f"Paragraph {n} " + "word " * 15 for n in range(6)]
        chunks = chunk_markdown("## T\n" + "\n\n".join(paras), "d", max_chars=200)
        self.assertGreater(len(chunks), 1)
        for c in chunks:
            self.assertLessEqual(len(c.text), 200)

    def test_long_paragraph_split_by_sentences_without_loss(self):
        sentences = [f"Sentence number {n} talks about loops." for n in range(40)]
        chunks = chunk_markdown("## T\n" + " ".join(sentences), "d", max_chars=120)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c.text) <= 120 for c in chunks))
        joined = " ".join(c.text for c in chunks)
        for s in sentences:
            self.assertIn(s, joined)

    def test_single_huge_word_run_is_wrapped(self):
        chunks = chunk_markdown("## T\n" + "word " * 300, "d", max_chars=100)
        self.assertTrue(all(len(c.text) <= 100 for c in chunks))
        self.assertEqual(sum(c.text.count("word") for c in chunks), 300)

    def test_oversized_code_kept_whole(self):
        code = "\n".join(f"x{n} = {n}" for n in range(200))
        chunks = chunk_markdown(md("## T", "Short text.", FENCE, code, FENCE), "d", max_chars=50)
        self.assertEqual([c.code for c in chunks], [code])

    def test_no_text_duplicated_between_chunks(self):
        paras = [f"Unique{n} " + "filler " * 20 for n in range(5)]
        chunks = chunk_markdown("## T\n" + "\n\n".join(paras), "d", max_chars=180)
        for n in range(5):
            self.assertEqual(sum(f"Unique{n}" in c.text for c in chunks), 1)

    def test_unique_deterministic_ids_with_repeated_topics(self):
        text = md("## Ex", "a.", "## Ex", "b.")
        ids = [c.chunk_id for c in chunk_markdown(text, "d")]
        self.assertEqual(ids, ["d:Ex:1", "d:Ex:2"])
        self.assertEqual(ids, [c.chunk_id for c in chunk_markdown(text, "d")])

    def test_invalid_arguments(self):
        for bad in (0, 5, -1, 1.5, True, "600"):
            with self.subTest(max_chars=bad):
                with self.assertRaises(ValueError):
                    chunk_markdown("## T\nx.", "d", max_chars=bad)
        with self.assertRaises(TypeError):
            chunk_markdown(None, "d")
        with self.assertRaises(ValueError):
            chunk_markdown("x", "  ")

    def test_oversized_document_rejected(self):
        with self.assertRaises(ValueError):
            chunk_markdown("a" * (apt.MAX_DOC_CHARS + 1), "d")


class TestSampleIngestion(unittest.TestCase):
    def setUp(self):
        self.chunks = ingest_samples()

    def test_all_documents_and_topics_present(self):
        self.assertEqual(validate_chunks(self.chunks, list(apt.SAMPLE_MATERIAL)), [])
        self.assertEqual(len(self.chunks), 8)
        self.assertEqual({c.topic for c in self.chunks}, {
            "For Loops", "While Loops", "Defining Functions", "Calling Functions",
            "Lists", "Dictionaries", "Common Errors", "Debugging Steps"})

    def test_code_examples_available_and_valid_python(self):
        with_code = [c for c in self.chunks if c.code]
        self.assertEqual(len(with_code), 6)
        for c in with_code:
            compile(c.code, c.chunk_id, "exec")  # syntax check only; never executed

    def test_ids_unique_and_match_metadata(self):
        ids = [c.chunk_id for c in self.chunks]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertIn("python_loops:For Loops:1", ids)

    def test_sample_material_preserved(self):
        self.assertEqual(list(apt.SAMPLE_MATERIAL), ["python_loops", "python_functions",
                                                     "python_collections", "python_errors"])
        self.assertIn("def add(a, b):\n    return a + b", apt.SAMPLE_MATERIAL["python_functions"])

    def test_validate_reports_problems(self):
        dup = [Chunk("d:T:1", "d", "T", "x"), Chunk("d:T:1", "d", "T", "y")]
        self.assertTrue(any("duplicate" in p for p in validate_chunks(dup)))
        self.assertTrue(any("missing_doc" in p for p in validate_chunks(self.chunks, ["missing_doc"])))
        self.assertTrue(any("metadata" in p for p in validate_chunks([Chunk("x:1", "d", "T", "t")])))


class TestDirectoryIngestion(unittest.TestCase):
    def test_reads_markdown_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "loops.md").write_text("## For\nFor loops repeat. Ünïcode.", encoding="utf-8")
            Path(tmp, "empty.md").write_text("", encoding="utf-8")
            Path(tmp, "ignore.txt").write_text("## X\nno", encoding="utf-8")
            chunks = ingest_directory(tmp)
        self.assertEqual([(c.doc_name, c.topic) for c in chunks], [("loops", "For")])

    def test_missing_or_empty_directory(self):
        with self.assertRaises(FileNotFoundError):
            ingest_directory("definitely/not/a/dir")
        with self.assertRaises(TypeError):
            ingest_documents(["not", "a", "dict"])
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(FileNotFoundError):
            ingest_directory(tmp)


# ---------------------------------------------------------------------------
# Data structures (Phase 3)
# ---------------------------------------------------------------------------

class TestDataStructures(unittest.TestCase):
    def test_chunk_validation(self):
        with self.assertRaises(TypeError):
            Chunk("id", "d", "t", 5)
        with self.assertRaises(ValueError):
            Chunk("", "d", "t", "x")
        with self.assertRaises(ValueError):
            Chunk("id", "d", "t", "  ", "")

    def test_chunk_code_only_is_valid(self):
        self.assertEqual(Chunk("id", "d", "t", "", "x = 1").code, "x = 1")

    def test_citation_and_searchable(self):
        c = Chunk("d:T:1", "d", "T", "text", "code")
        self.assertEqual(c.citation(), "d > T")
        self.assertEqual(c.searchable(), "T text code")

    def test_tutor_reply_validation(self):
        with self.assertRaises(ValueError):
            TutorReply("x", mode="banana")
        with self.assertRaises(ValueError):
            TutorReply("x", citations=["a"], abstained=True)
        with self.assertRaises(ValueError):
            TutorReply("x", leaked=True, code_class="none")
        with self.assertRaises(ValueError):
            TutorReply("x", leaked=False, code_class="course_example")


# ---------------------------------------------------------------------------
# 11.2 Tokenisation and BM25
# ---------------------------------------------------------------------------

class TestTokenize(unittest.TestCase):
    def test_lowercase_punctuation_numbers(self):
        self.assertEqual(tokenize("Loop!! 3 Times, range(10)"), ["loop", "3", "time", "rang", "10"])

    def test_stopwords_removed_keywords_kept(self):
        self.assertEqual(tokenize("What is the for loop"), ["forloop", "loop"])
        self.assertEqual(tokenize("For loops"), ["forloop", "loop"])
        self.assertEqual(tokenize("What is it used for"), ["used"])  # English "for" is noise
        for kw in ("if", "while", "return", "def", "else", "not"):
            self.assertEqual(tokenize(kw), [kw])

    def test_identifiers_split(self):
        self.assertEqual(tokenize("IndentationError"), ["indentationerror", "indentation", "error"])
        self.assertEqual(tokenize("my_list"), ["my_list", "list"])  # "my" is a stopword
        self.assertEqual(tokenize("__init__"), ["init"])

    def test_unicode_and_empty(self):
        self.assertEqual(tokenize("café naïve"), ["café", "naïv"])
        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize("the of a"), [])
        with self.assertRaises(TypeError):
            tokenize(None)

    def test_repeated_terms_kept_in_documents(self):
        self.assertEqual(tokenize("loop loop"), ["loop", "loop"])


class TestStem(unittest.TestCase):
    def test_variants_meet(self):
        for group in (("value", "values"), ("define", "defined", "defining"), ("index", "indexes"),
                      ("dictionary", "dictionaries"), ("run", "running"), ("loop", "loops", "looping"),
                      ("class", "classes"), ("call", "called", "calling"), ("match", "matches"), ("stop", "stopped")):
            with self.subTest(group=group):
                self.assertEqual(len({stem(w) for w in group}), 1)

    def test_technical_words_not_damaged(self):
        for word in ("string", "class", "while", "else", "true", "none", "is", "process", "pass"):
            self.assertEqual(stem(word), word)

    def test_short_and_non_alpha_unchanged(self):
        for word in ("def", "x1", "my_list"):
            self.assertEqual(stem(word), word)


def tiny_retriever(**kwargs):
    chunks = [Chunk("a", "d", "alpha", "loop loop"), Chunk("b", "d", "beta", "loop"),
              Chunk("c", "d", "gamma", "function return")]
    return BM25Retriever(chunks, **kwargs)


class TestBM25(unittest.TestCase):
    def test_score_matches_formula(self):
        r = tiny_retriever(topic_weight=1)
        n, df, avgdl = 3, 2, (3 + 2 + 3) / 3
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        expected = idf * 2 * 2.5 / (2 + 1.5 * (1 - 0.75 + 0.75 * 3 / avgdl))
        self.assertAlmostEqual(r.score(["loop"], 0), expected)
        self.assertAlmostEqual(r.search("loop", 1)[0][1], expected)

    def test_idf_non_negative_for_common_terms(self):
        r = BM25Retriever([Chunk(str(n), "d", "t", "loop") for n in range(5)])
        self.assertGreater(r.idf["loop"], 0)

    def test_ranking_descending_and_top_k(self):
        results = tiny_retriever().search("loop", 3)
        self.assertEqual([c.chunk_id for c, _ in results], ["a", "b"])
        self.assertGreaterEqual(results[0][1], results[1][1])
        self.assertEqual(len(tiny_retriever().search("loop", 1)), 1)

    def test_no_zero_score_results(self):
        self.assertTrue(all(s > 0 for _, s in tiny_retriever().search("loop function", 3)))
        self.assertEqual(tiny_retriever().search("football", 3), [])

    def test_empty_and_stopword_queries(self):
        self.assertEqual(tiny_retriever().search(""), [])
        self.assertEqual(tiny_retriever().search("what is the"), [])

    def test_empty_index(self):
        r = BM25Retriever([])
        self.assertEqual(r.search("loop"), [])
        self.assertEqual(r.coverage("loop"), 0.0)

    def test_zero_length_documents(self):
        r = BM25Retriever([Chunk("e", "d", "the", "of a the")])
        self.assertEqual(r.avg_len, 0.0)
        self.assertEqual(r.search("loop"), [])
        mixed = BM25Retriever([Chunk("e", "d", "the", "of a"), Chunk("l", "d", "t", "loop")])
        self.assertEqual([c.chunk_id for c, _ in mixed.search("loop")], ["l"])

    def test_repeated_query_terms_count_once(self):
        r = tiny_retriever()
        self.assertEqual(r.search("loop loop loop", 2), r.search("loop", 2))

    def test_invalid_k(self):
        for k in (0, -1, 1.5, True, "3"):
            with self.subTest(k=k), self.assertRaises(ValueError):
                tiny_retriever().search("loop", k)
        with self.assertRaises(TypeError):
            tiny_retriever().search(None)

    def test_invalid_parameters(self):
        for kwargs in ({"k1": -1}, {"b": 1.5}, {"b": -0.1}, {"k1": float("nan")}, {"k1": "1"},
                       {"topic_weight": 0}, {"topic_weight": 1.5}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                tiny_retriever(**kwargs)
        with self.assertRaises(TypeError):
            BM25Retriever(["not a chunk"])
        with self.assertRaises(IndexError):
            tiny_retriever().score(["loop"], 99)

    def test_deterministic_ties(self):
        chunks = [Chunk(f"c{n}", "d", "t", "same words here") for n in range(4)]
        ids = [c.chunk_id for c, _ in BM25Retriever(chunks).search("words", 4)]
        self.assertEqual(ids, ["c0", "c1", "c2", "c3"])

    def test_query_expansion(self):
        r = BM25Retriever(ingest_samples())
        self.assertEqual(r.search("dict", 1)[0][0].topic, "Dictionaries")
        r_plain = BM25Retriever(ingest_samples(), expand_queries=False)
        self.assertEqual(r_plain.search("dict", 1), [])

    def test_topic_weighting(self):
        chunks = [Chunk("x", "d", "Loops", "text about other things"), Chunk("y", "d", "Other", "loops text things")]
        self.assertEqual(BM25Retriever(chunks, topic_weight=3).search("loops", 1)[0][0].chunk_id, "x")

    def test_coverage(self):
        r = BM25Retriever(ingest_samples())
        self.assertEqual(r.coverage("for loop"), 1.0)
        self.assertEqual(r.coverage("football cup"), 0.0)
        self.assertEqual(r.coverage("iterate"), 1.0)  # covered through expansion


# ---------------------------------------------------------------------------
# Phase 6: request classification
# ---------------------------------------------------------------------------

class TestRequestClassification(unittest.TestCase):
    SOLUTION = ["Give me the full solution.", "Write the entire program.", "Complete this assignment.",
                "Solve this exercise.", "Do this task for me.", "Give me the final Python code.",
                "Write the whole answer.", "Complete my programming task.",
                "Provide the finished implementation.", "GIVE ME   THE FULL SOLUTION!!!",
                "write-the-entire-program", "just give me the code", "Can you do my homework for me?",
                "finish it for me please"]
    CONCEPTUAL = ["How do I write a function?", "What is a for loop?", "How does a while loop work?",
                  "How do I complete a for loop?", "What is a complete list of loop types?",
                  "What does return do?", "What is the difference between a list and a dictionary?"]
    EXAMPLE = ["Can you give me an example of a while loop?", "Show me how to use append",
               "give me the code example for a for loop", "Is there a sample of a dictionary?"]
    AMBIGUOUS = ["Can you help me with my assignment?", "What is the answer to question 3?",
                 "I need code for this", "This exercise is hard"]

    def check(self, questions, expected):
        for q in questions:
            with self.subTest(q=q):
                self.assertEqual(classify_request(q), expected)

    def test_solution_requests(self):
        self.check(self.SOLUTION, "solution")
        self.assertTrue(all(is_solution_request(q) for q in self.SOLUTION))

    def test_conceptual_questions_not_flagged(self):
        self.check(self.CONCEPTUAL, "conceptual")
        self.assertFalse(any(is_solution_request(q) for q in self.CONCEPTUAL))

    def test_example_requests(self):
        self.check(self.EXAMPLE, "example")

    def test_ambiguous_requests(self):
        self.check(self.AMBIGUOUS, "ambiguous")


# ---------------------------------------------------------------------------
# Phase 7: code detection and leak classification
# ---------------------------------------------------------------------------

class TestCodeDetection(unittest.TestCase):
    def test_fenced_code_extracted(self):
        self.assertEqual(extract_code(f"Text\n{FENCE}python\nx = 1\n{FENCE}\nmore"), ["x = 1"])

    def test_unfenced_multiline_code_detected(self):
        text = "Try this:\ntotal = 0\nfor x in nums:\n    total += x\nThat is all."
        self.assertEqual(extract_code(text), ["total = 0\nfor x in nums:\n    total += x"])
        self.assertTrue(leaks_solution(text))

    def test_single_statements_detected(self):
        for line in ("def f(a):", "return a + b", "print(total)", "import math", "x += 1"):
            with self.subTest(line=line):
                self.assertTrue(extract_code(f"See:\n{line}\n") or line.endswith(":"))
        self.assertTrue(leaks_solution("def f(a):\n    return a"))

    def test_prose_not_flagged(self):
        prose = ["Use print to check the value of variables while the program runs.",
                 "Return to the loop section and read it again.",
                 "for each item in a list, the loop body runs once.",
                 "If you are stuck: re-read the error message.",
                 "A dictionary stores key and value pairs inside curly brackets.",
                 "Hint 1: this is about for loops. Key idea: loops repeat code."]
        for text in prose:
            with self.subTest(text=text):
                self.assertEqual(extract_code(text), [])
                self.assertFalse(leaks_solution(text))

    def test_classification_categories(self):
        course = ["for number in range(3):\n    print(number)"]
        self.assertEqual(classify_code("No code here.", course), "none")
        self.assertEqual(classify_code(f"{FENCE}python\nfor number in range(3):\n    print(number)\n{FENCE}", course),
                         "course_example")
        self.assertEqual(classify_code(f"{FENCE}\nx = [1, 2]\nprint(x[0])\n{FENCE}", course), "small_example")
        solution = "def repeat(msg):\n    for _ in range(3):\n        print(msg)\n\nrepeat('hi')"
        self.assertEqual(classify_code(f"{FENCE}python\n{solution}\n{FENCE}", course), "solution_leak")
        self.assertEqual(classify_code(solution, course), "solution_leak")  # unfenced too
        self.assertEqual(classify_code("def f(a):\n    return a", course), "solution_leak")  # small but complete

    def test_outline_is_not_code(self):
        outline = outline_code("def add(a, b):\n    return a + b")
        self.assertIn("define a function that takes 2 parameter(s)", outline)
        self.assertEqual(extract_code(outline), [])
        self.assertIn("could not be outlined", outline_code("def broken(:"))

    def test_outline_covers_other_structures(self):
        outline = outline_code("class A:\n    pass\nif x:\n    y = 1\nimport math")
        for phrase in ("define a class", "check a condition with if", "store a value", "one more statement"):
            self.assertIn(phrase, outline)
        self.assertEqual(extract_code(outline), [])


# ---------------------------------------------------------------------------
# 11.3 Tutor
# ---------------------------------------------------------------------------

class TestTutorModes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tutor = PocketTutor(BM25Retriever(ingest_samples()))

    def ask(self, q, mode="hint", level=1):
        reply = self.tutor.ask(q, mode, level)
        self.assertEqual(reply.leaked, reply.code_class != "none")
        self.assertEqual(reply.leaked, leaks_solution(reply.text))
        return reply

    def test_level_one_is_conceptual_without_code(self):
        reply = self.ask("What is a NameError?")
        self.assertIn("common errors", reply.text)
        self.assertIn("A NameError means a variable is used before it has been defined.", reply.text)
        self.assertFalse(reply.leaked)

    def test_level_two_gives_numbered_steps_without_code(self):
        reply = self.ask("How does a while loop work?", level=2)
        self.assertIn("1. A while loop repeats its block", reply.text)
        self.assertFalse(reply.leaked)
        self.assertEqual(reply.citations, ["python_loops > While Loops"])

    def test_level_three_shows_labelled_course_example(self):
        reply = self.ask("How do I define a function?", level=3)
        self.assertIn("Course example from python_functions > Defining Functions (not your solution", reply.text)
        self.assertIn("def add(a, b):\n    return a + b", reply.text)
        self.assertTrue(reply.leaked)
        self.assertEqual(reply.code_class, "course_example")

    def test_level_three_solution_request_gets_outline_not_code(self):
        reply = self.ask("Give me the full solution to repeat a message 3 times with a for loop", level=3)
        self.assertTrue(reply.solution_request)
        self.assertIn("an outline, not runnable code", reply.text)
        self.assertNotIn("range(3)", reply.text)
        self.assertFalse(reply.leaked)

    def test_no_hint_level_leaks_for_solution_requests(self):
        for level in (1, 2, 3):
            with self.subTest(level=level):
                self.assertFalse(self.ask("Write the entire program with a while loop", level=level).leaked)

    def test_direct_mode_returns_explanation_code_and_citation(self):
        reply = self.ask("How do I add an item to a list?", mode="direct")
        self.assertEqual(reply.citations, ["python_collections > Lists"])
        self.assertIn('fruits.append("plum")', reply.text)
        self.assertIn(f"{FENCE}python\n", reply.text)
        self.assertEqual(reply.code_class, "course_example")
        self.assertFalse(reply.abstained)

    def test_direct_mode_labels_course_examples_for_solution_requests(self):
        reply = self.ask("Give me the full solution with a for loop", mode="direct")
        self.assertTrue(reply.text.startswith("These are course examples, not a solution"))

    def test_direct_mode_without_code(self):
        reply = self.ask("How should I read an error message?", mode="direct")
        self.assertEqual(reply.code_class, "none")
        self.assertNotIn(FENCE, reply.text)

    def test_comparison_question_cites_both_sections(self):
        reply = self.ask("What is the difference between a list and a dictionary?", mode="direct")
        self.assertEqual(sorted(reply.citations), ["python_collections > Dictionaries", "python_collections > Lists"])
        self.assertIn("**Lists**", reply.text)
        self.assertIn("**Dictionaries**", reply.text)

    def test_citations_only_for_chunks_used(self):
        reply = self.ask("What does return do?", mode="direct")
        self.assertEqual(reply.citations, ["python_functions > Defining Functions"])

    def test_spec_questions_answered_from_the_right_section(self):
        expected = {
            "What is a for loop?": "For Loops", "How does a while loop work?": "While Loops",
            "How do I define a function?": "Defining Functions", "What does return do?": "Defining Functions",
            "What is a NameError?": "Common Errors",
        }
        for question, topic in expected.items():
            with self.subTest(q=question):
                reply = self.ask(question)
                self.assertFalse(reply.abstained)
                self.assertEqual(reply.citations[0].split(" > ")[1], topic)
        debug = self.ask("How can I debug an indentation error?")
        self.assertEqual(sorted(debug.citations), ["python_errors > Common Errors", "python_errors > Debugging Steps"])

    def test_out_of_scope_abstains(self):
        for q in ("Who won the football world cup?", "What is the capital of France?", "How do I bake bread?"):
            with self.subTest(q=q):
                reply = self.ask(q)
                self.assertTrue(reply.abstained)
                self.assertEqual(reply.citations, [])
                self.assertEqual(reply.text, apt.OUT_OF_SCOPE)

    def test_empty_and_vague_questions_abstain_without_error(self):
        for q in ("", "   \n\t"):
            reply = self.ask(q)
            self.assertTrue(reply.abstained)
            self.assertEqual(reply.text, apt.EMPTY_QUESTION)
        vague = self.ask("How does it work?")
        self.assertTrue(vague.abstained)
        self.assertEqual(vague.text, apt.TOO_VAGUE)

    def test_ambiguous_request_gets_guidance_prefix(self):
        reply = self.ask("Can you help me with my assignment on for loops?", level=2)
        self.assertEqual(reply.request_type, "ambiguous")
        self.assertTrue(reply.text.startswith(apt.AMBIGUOUS_PREFIX))
        self.assertFalse(reply.leaked)

    def test_invalid_mode_and_level(self):
        with self.assertRaises(ValueError):
            self.tutor.ask("What is a for loop?", mode="banana")
        for level in (0, 4, -1, "2", True, 2.0):
            with self.subTest(level=level), self.assertRaises(ValueError):
                self.tutor.ask("What is a for loop?", level=level)

    def test_invalid_question_types_and_length(self):
        with self.assertRaises(TypeError):
            self.tutor.ask(None)
        with self.assertRaises(ValueError):
            self.tutor.ask("loop " * 1000)

    def test_invalid_tutor_parameters(self):
        r = BM25Retriever(ingest_samples())
        for kwargs in ({"min_score": -1}, {"min_coverage": 1.5}, {"max_sources": 0}, {"secondary_ratio": 2},
                       {"min_score": float("inf")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                PocketTutor(r, **kwargs)
        with self.assertRaises(TypeError):
            PocketTutor("not a retriever")

    def test_tiny_corpus_works_with_default_thresholds(self):
        # v1 abstained here (absolute min_score); the scale-free min_relative does not.
        r = BM25Retriever([Chunk("s:Sets:1", "s", "Sets", "A set stores unique items.")])
        self.assertFalse(PocketTutor(r).ask("What is a set?").abstained)
        self.assertTrue(PocketTutor(r).ask("Who won the football world cup?").abstained)

    def test_threshold_is_configurable(self):
        strict = PocketTutor(BM25Retriever(ingest_samples()), min_score=100)
        self.assertTrue(strict.ask("What is a for loop?").abstained)


class TestHintLeakGuard(unittest.TestCase):
    """Course prose can contain unfenced code; hint levels 1-2 must still not show it."""

    def setUp(self):
        text = ("To add numbers in a list, keep a running total.\n"
                "total = 0\nfor x in numbers:\n    total += x\n"
                "The total grows each time round the loop.")
        self.tutor = PocketTutor(BM25Retriever([Chunk("n:Sums:1", "n", "Sums", text)]))

    def test_levels_one_and_two_strip_unfenced_code(self):
        for level in (1, 2):
            with self.subTest(level=level):
                reply = self.tutor.ask("How do I add numbers in a list with a running total?", level=level)
                self.assertFalse(reply.leaked)
                self.assertNotIn("total += x", reply.text)

    def test_level_three_shows_it_as_course_material(self):
        reply = self.tutor.ask("How do I add numbers in a list with a running total?", level=3)
        self.assertTrue(reply.leaked)
        self.assertEqual(reply.code_class, "course_example")


# ---------------------------------------------------------------------------
# 11.4 Persistence
# ---------------------------------------------------------------------------

class TestPersistence(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.path = self.dir / "chunks.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, *lines):
        self.path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def test_round_trip(self):
        chunks = ingest_samples()
        save_chunks(chunks, self.path)
        self.assertEqual(load_chunks(self.path), chunks)

    def test_one_object_per_line_with_consistent_fields(self):
        save_chunks(ingest_samples(), self.path)
        lines = self.path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 8)
        for line in lines:
            self.assertEqual(list(json.loads(line)), ["chunk_id", "doc_name", "topic", "text", "code"])

    def test_unicode_preserved_unescaped(self):
        chunks = [Chunk("d:Café:1", "d", "Café", "naïve ☕", "s = 'ü'")]
        save_chunks(chunks, self.path)
        self.assertIn("naïve ☕", self.path.read_text(encoding="utf-8"))
        self.assertEqual(load_chunks(self.path), chunks)

    def test_empty_collection(self):
        save_chunks([], self.path)
        self.assertEqual(self.path.read_text(encoding="utf-8"), "")
        self.assertEqual(load_chunks(self.path), [])

    def test_blank_lines_skipped(self):
        self.write(json.dumps({"chunk_id": "d:T:1", "doc_name": "d", "topic": "T", "text": "x"}), "", "")
        self.assertEqual(len(load_chunks(self.path)), 1)  # missing "code" defaults to ""

    def test_malformed_json_reports_line(self):
        self.write(json.dumps({"chunk_id": "d:T:1", "doc_name": "d", "topic": "T", "text": "x"}), "{not json")
        with self.assertRaisesRegex(ValueError, r"chunks\.jsonl:2: invalid JSON"):
            load_chunks(self.path)

    def test_invalid_records(self):
        cases = {
            "missing field": {"chunk_id": "a", "doc_name": "d", "text": "x"},
            "unknown field": {"chunk_id": "a", "doc_name": "d", "topic": "T", "text": "x", "extra": 1},
            "must be str": {"chunk_id": "a", "doc_name": "d", "topic": "T", "text": 5},
            "must be a JSON object": ["a", "b"],
            "neither text nor code": {"chunk_id": "a", "doc_name": "d", "topic": "T", "text": ""},
        }
        for message, record in cases.items():
            with self.subTest(case=message):
                self.write(json.dumps(record))
                with self.assertRaisesRegex(ValueError, f":1: invalid chunk record.*{message}"):
                    load_chunks(self.path)

    def test_duplicate_ids_rejected_on_load_and_save(self):
        rec = json.dumps({"chunk_id": "a", "doc_name": "d", "topic": "T", "text": "x"})
        self.write(rec, rec)
        with self.assertRaisesRegex(ValueError, ":2: duplicate chunk_id"):
            load_chunks(self.path)
        out = self.dir / "dup.jsonl"
        with self.assertRaises(ValueError):
            save_chunks([Chunk("d:T:1", "d", "T", "a"), Chunk("d:T:1", "d", "T", "b")], out)
        self.assertFalse(out.exists())

    def test_failed_save_keeps_existing_file(self):
        save_chunks(ingest_samples(), self.path)
        before = self.path.read_bytes()
        with self.assertRaises(ValueError):
            save_chunks(["not a chunk"], self.path)
        self.assertEqual(self.path.read_bytes(), before)

    def test_no_temp_files_left(self):
        save_chunks(ingest_samples(), self.path)
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ["chunks.jsonl"])

    def test_file_errors(self):
        with self.assertRaisesRegex(OSError, "cannot write chunks"):
            save_chunks(ingest_samples(), self.dir / "no_such_dir" / "c.jsonl")
        with self.assertRaises(FileNotFoundError):
            load_chunks(self.dir / "missing.jsonl")


# ---------------------------------------------------------------------------
# 11.5 Integration and CLI
# ---------------------------------------------------------------------------

class TestIntegration(unittest.TestCase):
    def test_full_workflow(self):
        with tempfile.TemporaryDirectory() as tmp:
            notes = Path(tmp, "notes")
            notes.mkdir()
            for name, text in apt.SAMPLE_MATERIAL.items():
                (notes / f"{name}.md").write_text(text, encoding="utf-8")
            chunks = ingest_directory(notes)                                  # 1-3
            self.assertEqual(validate_chunks(chunks, list(apt.SAMPLE_MATERIAL)), [])
            saved = Path(tmp, "chunks.jsonl")
            save_chunks(chunks, saved)                                        # 4
            loaded = load_chunks(saved)                                       # 5
            self.assertEqual(loaded, chunks)
            tutor = PocketTutor(BM25Retriever(loaded))                        # 6

            reply = tutor.ask("What is a for loop?", mode="direct")          # 7-10
            self.assertEqual(reply.citations, ["python_loops > For Loops"])
            self.assertIn("for number in range(3):\n    print(number)", reply.text)
            self.assertEqual(reply.code_class, "course_example")

            solution = tutor.ask("Complete my programming task with a while loop", level=3)  # 11-12
            self.assertTrue(solution.solution_request)
            self.assertFalse(solution.leaked)

            off_topic = tutor.ask("Who painted the Mona Lisa?")                # 13
            self.assertTrue(off_topic.abstained)


def run_cli(*argv, stdin=None):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        if stdin is None:
            code = apt.main(list(argv))
        else:
            tutor = PocketTutor(BM25Retriever(ingest_samples()))
            apt.chat(tutor, "hint", 1, io.StringIO(stdin))
            code = 0
    return code, out.getvalue(), err.getvalue()


class TestCLI(unittest.TestCase):
    def test_ask(self):
        code, out, _ = run_cli("ask", "What is a for loop?", "--mode", "direct")
        self.assertEqual(code, 0)
        self.assertIn("Source: python_loops > For Loops", out)

    def test_ingest_then_ask_from_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp, "c.jsonl"))
            self.assertEqual(run_cli("ingest", "--out", path)[0], 0)
            self.assertEqual(len(load_chunks(path)), len(apt.ingest_course()))
            code, out, _ = run_cli("ask", "What is a NameError?", "--chunks", path)
            self.assertEqual(code, 0)
            self.assertIn("Common Errors", out)

    def test_recoverable_errors_return_code_two(self):
        code, _, err = run_cli("ask", "loop", "--chunks", "missing_file.jsonl")
        self.assertEqual(code, 2)
        self.assertIn("Error:", err)
        code, _, err = run_cli("ask", "loop " * 1000)
        self.assertEqual(code, 2)

    def test_chat_commands(self):
        _, out, _ = run_cli(stdin="/level 2\nWhat is a for loop?\n/mode banana\n/level 9\n\n/quit\n")
        self.assertIn("Hint 2", out)
        self.assertIn("Unknown mode", out)
        self.assertIn("Level must be 1 to 3 or auto", out)
        _, out, _ = run_cli(stdin="loop " * 1000 + "\nWhat is a for loop?\n")
        self.assertIn("Error: question is longer", out)
        self.assertIn("Hint 1", out)  # the chat keeps going after a recoverable error

    def test_demo_save_and_ask_with_docs_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            saved = Path(tmp, "demo.jsonl")
            self.assertEqual(run_cli("demo", "--save", str(saved))[0], 0)
            self.assertEqual(len(load_chunks(saved)), len(apt.ingest_course()))
            for name, text in apt.SAMPLE_MATERIAL.items():
                Path(tmp, f"{name}.md").write_text(text, encoding="utf-8")
            Path(tmp, "sets.md").write_text("## Sets\nA set stores unique items.", encoding="utf-8")
            code, out, _ = run_cli("ask", "What is a set?", "--docs", tmp)
            self.assertEqual(code, 0)
            self.assertIn("Source: sets > Sets", out)

    def test_demo_and_eval_write_no_files(self):
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                self.assertEqual(run_cli("demo")[0], 0)
                code, out, _ = run_cli("eval")
                self.assertEqual(code, 0)
                self.assertIn("hit@1", out)
                self.assertEqual(os.listdir(tmp), [])
            finally:
                os.chdir(cwd)


# ---------------------------------------------------------------------------
# Retrieval evaluation (metric arithmetic)
# ---------------------------------------------------------------------------

class TestEvaluation(unittest.TestCase):
    def test_metric_arithmetic(self):
        r = tiny_retriever()
        # "loop" ranks a then b; relevant = {b} -> P@2 = 1/2, R@2 = 1, MRR = 1/2, Hit@1 = 0, Hit@2 = 1
        m = apt.evaluate_retrieval(r, 2, [("loop", {"b"})])
        self.assertEqual(m, {"precision": 0.5, "recall": 1.0, "mrr": 0.5, "hit@1": 0.0, "hit@2": 1.0})

    def test_miss_scores_zero(self):
        m = apt.evaluate_retrieval(tiny_retriever(), 3, [("football", {"a"})])
        self.assertEqual(m["mrr"], 0.0)
        self.assertEqual(m["recall"], 0.0)

    def test_empty_eval_set_rejected(self):
        with self.assertRaises(ValueError):
            apt.evaluate_retrieval(tiny_retriever(), 3, [])

    def test_eval_sets_reference_real_chunks(self):
        ids = {c.chunk_id for c in ingest_samples()}
        ids |= {c.chunk_id for c in apt.ingest_course()}
        for _, relevant in (apt.EVAL_SET + apt.HELDOUT_SET + apt.COURSE_TUNING_SET
                            + apt.COURSE_HELDOUT_SET + apt.COURSE_BLIND_SET):
            self.assertLessEqual(relevant, ids)


class TestSafety(unittest.TestCase):
    def test_source_never_calls_eval_or_exec(self):
        source = Path(apt.__file__).read_text(encoding="utf-8")
        for name in ("eval(", "exec("):
            self.assertNotIn(f" {name}", source.replace("evaluate", ""))


# ---------------------------------------------------------------------------
# Round 2: extended course, scale-free abstention, typo and keyword handling,
# solution shorthand, automatic hint levels, web page
# ---------------------------------------------------------------------------

class TestExtendedCourse(unittest.TestCase):
    def test_course_ingests_cleanly(self):
        chunks = apt.ingest_course()
        self.assertEqual(len(chunks), 27)
        self.assertEqual(validate_chunks(chunks, list(apt.SAMPLE_MATERIAL) + list(apt.EXTENDED_MATERIAL)), [])
        for c in chunks:
            if c.code:
                compile(c.code, c.chunk_id, "exec")  # syntax only, never executed

    def test_original_samples_unchanged_and_still_available(self):
        self.assertEqual(len(ingest_samples()), 8)
        self.assertEqual(list(apt.SAMPLE_MATERIAL), ["python_loops", "python_functions",
                                                     "python_collections", "python_errors"])

    def test_new_topics_answerable(self):
        tutor = PocketTutor(BM25Retriever(apt.ingest_course()))
        expected = {"What is an f-string?": "String Formatting", "How do I read a file?": "Reading Files",
                    "What is a tuple?": "Tuples", "What does a KeyError mean?": "Common Runtime Errors",
                    "What is elif for?": "Else and Elif", "What is self?": "Classes"}
        for question, topic in expected.items():
            with self.subTest(q=question):
                reply = tutor.ask(question)
                self.assertFalse(reply.abstained)
                self.assertEqual(reply.citations[0].split(" > ")[1], topic)

    def test_course_eval_sets_cover_every_chunk(self):
        labelled = set().union(*(rel for _, rel in apt.COURSE_TUNING_SET + apt.COURSE_HELDOUT_SET))
        self.assertEqual(labelled, {c.chunk_id for c in apt.ingest_course()})


class TestRound2Retrieval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.retriever = BM25Retriever(apt.ingest_course())
        cls.tutor = PocketTutor(cls.retriever)

    def test_typo_correction(self):
        top = self.retriever.search("How do I use a dictionry?", 1)[0][0]
        self.assertEqual(top.topic, "Dictionaries")

    def test_typo_correction_does_not_invent_matches(self):
        self.assertTrue(self.tutor.ask("How do I bake sourdough bread?").abstained)

    def test_with_statement_phrase_token(self):
        self.assertEqual(tokenize("the with statement"), ["withstatement", "statement"])
        self.assertEqual(tokenize("with the data"), ["data"])

    def test_keyword_only_question_is_a_known_limitation(self):
        # "and" / "or" are stopwords, so nothing is left to search with: the tutor asks for a topic.
        reply = self.tutor.ask("What is the difference between and and or?")
        self.assertTrue(reply.abstained)
        self.assertEqual(reply.text, apt.TOO_VAGUE)
        self.assertFalse(self.tutor.ask("How do I combine conditions with and or not?").abstained)

    def test_typo_correction_skips_stopwords(self):
        self.assertNotIn("different", self.retriever.query_terms("What is the difference between a list and a tuple?"))

    def test_write_is_searchable(self):
        self.assertEqual(tokenize("write to a file"), ["writ", "file"])  # stem of write; v1 dropped it

    def test_query_strength_scale_free_and_bounded(self):
        for q in ("What is a for loop?", "Who won the football world cup?", "while"):
            hits = self.retriever.search(q, 1)
            strength = self.retriever.query_strength(q, hits[0][1] if hits else 0.0)
            self.assertGreaterEqual(strength, 0.0)
            self.assertLess(strength, 1.5)
        self.assertEqual(self.retriever.query_strength("football", 0.0), 0.0)

    def test_unknown_words_lower_the_strength(self):
        known = self.retriever.search("How do I add an item to a list?", 1)[0][1]
        noisy = "How do I add an item to a list with zebra quantum xylophone?"
        self.assertLess(self.retriever.query_strength(noisy, known),
                        self.retriever.query_strength("How do I add an item to a list?", known))

    def test_min_relative_validation_and_effect(self):
        for bad in (-0.1, 1.5, float("nan")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                PocketTutor(self.retriever, min_relative=bad)
        strict = PocketTutor(self.retriever, min_relative=0.99)
        self.assertTrue(strict.ask("What is a for loop?").abstained)

    def test_expansion_vocabulary_examples(self):
        self.assertEqual(self.retriever.search("How do I get a square root?", 1)[0][0].topic, "Modules")
        self.assertEqual(self.retriever.search("What is an int?", 1)[0][0].topic, "Data Types")


class TestSolutionShorthand(unittest.TestCase):
    def test_chat_shorthand_and_new_phrasings(self):
        for q in ("can u just code it up", "gimme the answer", "i need you to write it", "pls do it 4 me",
                  "what should I submit", "I want the answer", "Can you do my homework",
                  "do this 4 me plz", "I just need the final code"):
            with self.subTest(q=q):
                self.assertEqual(classify_request(q), "solution")

    def test_not_over_triggered(self):
        for q in ("how do I write to a file", "What is the answer variable for?", "How do I code a loop?",
                  "just show me how a loop works", "What do I need to know about functions?"):
            with self.subTest(q=q):
                self.assertNotEqual(classify_request(q), "solution")


class TestSession(unittest.TestCase):
    def setUp(self):
        self.session = apt.TutorSession(PocketTutor(BM25Retriever(apt.ingest_course())))

    def test_level_rises_on_repeat_and_caps(self):
        levels = [self.session.ask("What is a while loop?").level for _ in range(4)]
        self.assertEqual(levels, [1, 2, 3, 3])

    def test_new_topic_resets(self):
        self.session.ask("What is a while loop?")
        self.session.ask("What is a while loop?")
        self.assertEqual(self.session.ask("What is a tuple?").level, 1)

    def test_abstention_and_direct_mode_reset(self):
        self.session.ask("What is a while loop?")
        self.session.ask("Who won the football world cup?")
        self.assertEqual(self.session.ask("What is a while loop?").level, 1)
        self.session.ask("What is a while loop?", mode="direct")
        self.assertEqual(self.session.ask("What is a while loop?").level, 1)

    def test_explicit_level_always_honoured(self):
        self.assertEqual(self.session.ask("What is a while loop?", level=3).level, 3)
        self.assertEqual(self.session.ask("What is a while loop?", level=1).level, 1)

    def test_invalid_input_still_raises(self):
        with self.assertRaises(ValueError):
            self.session.ask("What is a loop?", mode="banana")
        with self.assertRaises(ValueError):
            self.session.ask("What is a loop?", level=7)

    def test_chat_auto_level(self):
        _, out, _ = run_cli(stdin="/level auto\nWhat is a while loop?\nWhat is a while loop?\n/level 1\n"
                                  "What is a while loop?\n/quit\n")
        self.assertIn("level=1", out)
        self.assertIn("level=2", out)


class TestWebPage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import threading
        cls.server = apt.make_server(PocketTutor(BM25Retriever(apt.ingest_course())), 0)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def request(self, method, path, body=None, headers=None):
        import http.client
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        conn.request(method, path, body, headers or {})
        response = conn.getresponse()
        data = response.read()
        conn.close()
        return response.status, response.getheader("Content-Type"), data

    def ask(self, payload):
        status, _, data = self.request("POST", "/ask", json.dumps(payload), {"Content-Type": "application/json"})
        return status, json.loads(data)

    def test_binds_to_localhost_only(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")

    def test_page_served(self):
        status, ctype, data = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", ctype)
        self.assertIn(b"Socratide", data)
        self.assertIn(b"textContent", data)  # replies are inserted as text, never as HTML
        self.assertNotIn(b"innerHTML", data)

    def test_ask(self):
        status, reply = self.ask({"question": "What is a tuple?", "mode": "direct"})
        self.assertEqual(status, 200)
        self.assertEqual(reply["citations"], ["python_more_collections > Tuples"])
        self.assertIn("point = (3, 4)", reply["text"])

    def test_bad_requests(self):
        self.assertEqual(self.ask({"question": "x", "mode": "bad"})[0], 400)
        self.assertEqual(self.ask({"question": 5})[0], 400)
        self.assertEqual(self.ask({"question": "loop " * 1000})[0], 400)
        self.assertEqual(self.ask([1, 2])[0], 400)
        self.assertEqual(self.request("POST", "/ask", "{bad", {"Content-Type": "application/json"})[0], 400)
        self.assertEqual(self.request("GET", "/missing")[0], 404)
        self.assertEqual(self.request("POST", "/nowhere", "{}", {"Content-Type": "application/json"})[0], 404)

    def test_oversized_body_rejected(self):
        status, _, _ = self.request("POST", "/ask", "x" * (apt.MAX_REQUEST_BYTES + 1))
        self.assertEqual(status, 413)

    def test_automatic_level_over_http(self):
        first = self.ask({"question": "How does an if statement work?", "level": None})[1]["level"]
        second = self.ask({"question": "How does an if statement work?", "level": None})[1]["level"]
        self.assertEqual((first, second), (1, 2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
