import unittest
from unittest.mock import patch

import research_tools as tools


class ResearchToolsTest(unittest.TestCase):
    def test_manual_search_dispatches_to_the_catalog_or_pubmed(self):
        with (
            patch.object(tools, "icf_lookup", return_value={"status": "verified"}) as lookup,
            patch.object(tools, "icf_search", return_value={"status": "ok"}) as icf,
            patch.object(tools, "pubmed_search", return_value={"status": "ok"}) as pubmed,
        ):
            self.assertEqual(tools.search_catalog("icf", " d450 "), {"status": "verified"})
            self.assertEqual(tools.search_catalog("icf", "ходьба"), {"status": "ok"})
            self.assertEqual(tools.search_catalog("pubmed", "stroke gait"), {"status": "ok"})
            lookup.assert_called_once_with("d450")
            icf.assert_called_once_with("ходьба")
            pubmed.assert_awaited_once_with("stroke gait")
        with self.assertRaises(tools.ResearchInputError):
            tools.search_catalog("other", "d450")

    def test_icf_verification_checks_release_and_entity_title(self):
        base = "/icd/release/11/2026-01/icf"
        entity = base + "/123456"
        uri = "http://id.who.int" + entity
        with (
            patch.object(tools, "who_settings", return_value=(("test", "secret"), "2026-01")),
            patch.object(tools, "who_read", side_effect=[
                {"stemId": uri}, {"title": {"@value": "Ходьба"}},
            ]) as read,
        ):
            result = tools.icf_lookup("D450")
        self.assertEqual(result, {
            "status": "verified", "code": "d450", "title": "Ходьба",
            "release": "2026-01", "uri": uri,
        })
        self.assertEqual([call.args[0] for call in read.call_args_list],
                         [base + "/codeinfo/d450", entity])

    def test_unknown_code_missing_credentials_and_private_query(self):
        self.assertEqual(tools.icf_lookup("p450")["status"], "invalid")
        with (
            patch.object(tools, "who_settings", return_value=(("test", "secret"), "2026-01")),
            patch.object(tools, "who_read", return_value=None),
        ):
            self.assertEqual(tools.icf_lookup("d450")["status"], "not_found")
        with patch.object(tools, "who_settings", side_effect=tools.ResearchInputError("credentials")):
            self.assertEqual(tools.icf_lookup("d450")["status"], "unavailable")
        with self.assertRaises(tools.ResearchInputError):
            tools.private_query("реабилитация [ИМЯ_1234]")
        self.assertEqual(tools.private_query("stroke gait rehabilitation"), "stroke gait rehabilitation")


if __name__ == "__main__":
    unittest.main()
