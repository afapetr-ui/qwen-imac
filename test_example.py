"""Tests use invented material only. They do not require llama-server."""
import unittest
from unittest.mock import patch
from contextlib import nullcontext
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace

from example import Archive, SYSTEM, dialogue, prepare
import run


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.cases = dialogue()
        self.question = self.cases[2][0]

    def test_schedule(self):
        archive = Archive()
        data = prepare(archive, self.question, True)
        self.assertEqual(data["messages"][-1]["content"], "среду\nгр7 зал2 17ч\nЗал?")
        self.assertEqual(data["grammar"], "root ::= [0-9]")
        self.assertEqual(archive.source[-1]["content"], self.question)
        self.assertEqual(prepare(Archive(), self.question, False), {"messages": archive.source})

    def test_duplicate(self):
        query = self.question.replace("Группа 8", "Группа 7")
        self.assertEqual(prepare(Archive(), query, True)["messages"][-1]["content"], query)

    def test_day_mismatch(self):
        query = self.question.replace("группа 7?", "группа 7 в пятницу?")
        self.assertEqual(prepare(Archive(), query, True)["messages"][-1]["content"], query)

    def test_missing_group(self):
        query = self.question.replace("группа 7?", "группа 45?")
        self.assertEqual(prepare(Archive(), query, True)["messages"][-1]["content"], query)

    def test_one_question_preserves_wording(self):
        import rawfocus
        for group in (7, 8, 9, 11, 4, 3):
            q = self.question.replace("группа 7?", f"группа {group}?")
            data = run.standalone(rawfocus.Archive(), q, True)
            self.assertEqual(data["messages"][0]["content"].splitlines(),
                             [q.splitlines()[0], q.splitlines()[group], q.splitlines()[-1]])
            self.assertEqual(data["grammar"], "root ::= [0-9]")

    def test_one_question_no_narrow_grammar_for_two_digits(self):
        import rawfocus
        q = self.question.replace("Группа 7 — зал 2,", "Группа 7 — зал 12,")
        self.assertNotIn("grammar", run.standalone(rawfocus.Archive(), q, True))

    def test_two_digit_hall(self):
        query = self.question.replace("Группа 7 — зал 2,", "Группа 7 — зал 12,")
        data = prepare(Archive(), query, True)
        self.assertNotIn("grammar", data)
        self.assertIn("зал12", data["messages"][-1]["content"])

    def test_restore(self):
        archive = Archive()
        prepare(archive, self.question, True)
        data = prepare(archive, "Сравни все группы. Кто начинает раньше?", True)
        self.assertEqual(data["messages"], archive.source)

    def test_recall(self):
        archive = Archive()
        prepare(archive, self.question, True)
        data = prepare(archive, self.cases[3][0], True)
        self.assertIn("гр5 зал3 15ч", data["messages"][-1]["content"])
        self.assertNotIn("grammar", data)

    def test_text_selection(self):
        for i in (0, 1):
            q = self.cases[i][0]
            data = prepare(Archive(), q, True)
            text = data["messages"][-1]["content"]
            self.assertLess(len(text), len(q))
            self.assertIn(text.splitlines()[0], q)
            self.assertIn(self.cases[i][1].lower(), text.lower())
            self.assertNotIn("grammar", data)

    def test_multiple_sentences(self):
        q = "Актёр держит на ладони мяч. " + self.cases[0][0]
        self.assertEqual(prepare(Archive(), q, True)["messages"][-1]["content"], q)

    def test_twenty(self):
        a = Archive()
        a.append(dict(role="system", content=SYSTEM))
        grammar = []
        for i, (query, answer) in enumerate(self.cases, 1):
            if "grammar" in prepare(a, query, True):
                grammar.append(i)
            a.append(dict(role="assistant", content=answer))
        self.assertEqual(len(self.cases), 20)
        self.assertEqual(grammar, [3, 6] + list(range(11, 19)))
        self.assertEqual([msg["content"] for msg in a.source[1::2]], [q for q, _ in self.cases])

    def test_runner_accepts_only_exact_answers(self):
        for mode in ("compact", "full"):
            for fail in (True, False):
                answers = iter([v for _, v in self.cases])
                seen = []
                def mock_query(addr, payload):
                    seen.append(payload)
                    ans = next(answers)
                    if fail and len(seen) == 3:
                        ans = "9"
                    return dict(choices=[dict(message=dict(content=ans), finish_reason="stop")],
                                timings=dict(prompt_n=5, predicted_n=2, prompt_ms=32, predicted_ms=30))
                with patch.object(run, "query", mock_query), patch.object(
                        run, "server", return_value=nullcontext(("fake", 0))), redirect_stdout(StringIO()):
                    rc = run.run(SimpleNamespace(mode=mode, quick=False, batch_threads=4))
                self.assertEqual(rc, int(fail))
                self.assertEqual(len(seen), 20)
                self.assertEqual(seen[3]["messages"][-2]["content"], "9" if fail else "2")


if __name__ == "__main__":
    unittest.main()
