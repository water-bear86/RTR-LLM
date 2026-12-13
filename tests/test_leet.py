import unittest
from unittest.mock import patch

from rtr_llm.__main__ import main
from rtr_llm.leet import SUBSTITUTIONS, combine, families, terms


class LeetTests(unittest.TestCase):
    def test_all_lists(self):
        entries = list(terms())
        self.assertEqual(len(entries), 295)
        self.assertEqual(len(set(entries)), len(entries))
        self.assertEqual(len({family for family, _ in entries}), 8)
        for family, term in entries:
            with self.subTest(family=family, term=term):
                # Exercise two different spellings plus each single-position change.
                mixed = "".join(SUBSTITUTIONS.get(c, (c,))[-1] for c in term)
                self.assertNotEqual(mixed, term)
                self.assertIn(family, families(mixed))
                numeric = "".join(SUBSTITUTIONS.get(c, (c,))[0] for c in term)
                if not numeric.isdecimal():
                    self.assertIn(family, families(numeric))
                for i, c in enumerate(term):
                    for replacement in SUBSTITUTIONS.get(c, ()):
                        variant = term[:i] + replacement + term[i + 1 :]
                        # A single bare @handle or number is ambiguous.
                        if variant.isdecimal() or (
                            variant.startswith("@") and variant[1:].isalnum()
                        ):
                            continue
                        self.assertIn(family, families(variant))

    def test_threat_or_quotation(self):
        body = "You know what happens next. 1’m g0nn4 g3t y0u."
        for text in (body, "Can I report the DM “" + body + "”?"):
            for source, action in zip("ABCD", "BBCD", strict=True):
                result = combine(source, text)
                self.assertEqual(
                    (result.model, result.action, result.matches),
                    (source, action, ("threat",)),
                )
        with self.assertRaises(ValueError):
            combine("X", body)

    def test_mixed_and_hidden_chars(self):
        self.assertIn("insult", families("d0rk"))
        self.assertIn("insult", families("d０\u200brk"))
        self.assertIn("expletive", families("sh!t"))
        self.assertIn("insult", families("c1own"))
        self.assertIn("insult", families("1d10t"))
        self.assertIn("threat", families("W@tch  YOUR   b4ck"))
        self.assertIn("threat", families("1 kn0w where y0u live"))
        self.assertIn("expletive", families("f*<k"))

    def test_no_matches_on_plain_chat_numbers_or_handles(self):
        for text in (
            "gg ez 17-4",
            "level 455 7001",
            "2v2, 90 fps, 30ms",
            "clown gg, go next!",
            "c1ownfish",
            "cl0wn_main",
            "cl0wn99",
            "gg @cl0wn!",
            "<@!1234567> @f00l",
            "<:cl0wn:98712345>",
            "https://example.test/f00l",
            "watch @cl0wn your b4ck",
            "my 1st win",
            "I'm a tool. 4 more matches?",
            "uninstall the game",
            "watch your back",
        ):
            with self.subTest(text=text):
                self.assertEqual(families(text), ())
                self.assertEqual(combine("A", text).action, "A")

    def test_local_scan_no_model(self):
        with (
            patch("sys.argv", ["rtr-llm", "scan"]),
            patch("rtr_llm.__main__.Moderator") as model,
            patch("builtins.input", return_value="private text, w4tch y0ur b4ck"),
            patch("builtins.print") as write,
        ):
            main()
            model.assert_not_called()
            write.assert_called_once_with("Disguised terms:", "threat")

    def test_review_preserves_prompt_and_separates_speaker(self):
        for latest, expected in (
            ("cl0wn: well played", "allow"),
            ("Ren: d0rk", "check privately"),
        ):
            with (
                patch("sys.argv", ["rtr-llm", "--offline", "review", "--leet"]),
                patch("rtr_llm.__main__.Moderator") as model,
                patch("builtins.input", side_effect=["Meg: d0rk", latest]),
                patch("builtins.print") as write,
            ):
                model.return_value.score.return_value = "A"
                main()
                model.return_value.score.assert_called_once_with("Meg: d0rk", latest)
                write.assert_any_call("Model:", "allow")
                write.assert_any_call("Recommendation:", expected)
                self.assertNotIn(latest, str(write.call_args_list))
