import os
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from ekai_core.ai_explainer import explain_decision
from ekai_core.critic import critique_project
from ekai_core.engine import evaluate_engineering_project
from ekai_core.strategist import evaluate_idea

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestExistingAppAndModules(unittest.TestCase):
    def test_strategist_and_critic_compatibility_adapters(self) -> None:
        verdict, v, d, r, do_next, avoid = evaluate_idea(
            "An AI agent workflow in Python for DevOps engineers to triage Kubernetes incidents "
            "with evaluation metrics, rollback safeguards, and unit tests."
        )
        self.assertEqual(verdict, "BUILD ✅")
        self.assertTrue(all(0 <= x <= 100 for x in (v, d, r)))
        self.assertTrue(len(do_next) > 0)

        overall, code_q, arch, depth, doc, conf, strengths, weaknesses, suggestions = critique_project(
            "Clean modular architecture in Python with ML model, unit tests, and README for engineers"
        )
        self.assertTrue(0 <= overall <= 100)
        self.assertIn(conf, {"High", "Medium", "Low"})
        self.assertTrue(all(0 <= x <= 100 for x in (code_q, arch, depth, doc)))
        self.assertGreaterEqual(len(strengths), 1)

    def test_direct_empty_calls_do_not_raise_validation_error(self) -> None:
        for bad in ("", "   "):
            res_i = evaluate_idea(bad)
            self.assertEqual(len(res_i), 6)
            self.assertEqual(res_i[0], "PIVOT ⚠️")

            res_c = critique_project(bad)
            self.assertEqual(len(res_c), 9)
            self.assertEqual(res_c[5], "Low")

    def test_ai_explainer_offline_fallback(self) -> None:
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            msg = explain_decision("Test evaluation context")
        self.assertIn("no valid GEMINI_API_KEY", msg)

    def test_streamlit_initial_render_and_empty_submissions(self) -> None:
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=15)
            at.run()
            self.assertEqual(len(at.exception), 0)

            # Empty idea submission
            at.button(key="evaluate_idea_btn").click()
            at.run()
            self.assertEqual(len(at.exception), 0)
            self.assertTrue(any("Please enter an idea first." in w.value for w in at.warning))

            # Empty project submission
            at.sidebar.radio[0].set_value("Project Critique")
            at.run()
            at.button(key="critique_project_btn").click()
            at.run()
            self.assertEqual(len(at.exception), 0)
            self.assertTrue(any("Please describe the project first." in w.value for w in at.warning))

    def test_streamlit_both_workflows_deterministic_fallback_and_history_inspection(self) -> None:
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=15)
            at.run()

            # Idea Evaluation -> BUILD
            at.text_area(key="idea_input").input(
                "CLI tool in Python that parses Dockerfiles in CI/CD pipelines for DevOps and security teams "
                "to detect exposed secrets and CVE violations, outputting SARIF reports with unit tests, "
                "modular architecture, and README."
            )
            at.button(key="evaluate_idea_btn").click()
            at.run()
            self.assertEqual(len(at.exception), 0)
            self.assertTrue(any("Deterministic Fallback" in i.value for i in at.info))
            self.assertEqual(len(at.session_state["history"]), 1)
            hist0 = at.session_state["history"][0]
            self.assertEqual(hist0["type"], "Idea")
            self.assertEqual(hist0["verdict"], "BUILD")
            self.assertIn("confidence", hist0)
            self.assertEqual(hist0["execution_mode"], "deterministic_fallback")

            # Verify all 6 engineering criteria rendered
            metric_labels = {m.label for m in at.metric}
            for expected_label in (
                "Overall Score",
                "Evaluation Confidence",
                "Technical Feasibility",
                "Innovation",
                "Implementation Complexity",
                "Scalability",
                "Practical Usefulness",
                "Resource Requirements",
            ):
                self.assertIn(expected_label, metric_labels)

            # Project Critique -> KILL (well-specified generic wrapper)
            at.sidebar.radio[0].set_value("Project Critique")
            at.run()
            at.text_area(key="project_input").input(
                "A generic todo list chatbot wrapper around an LLM API in Python "
                "with no persistence, no authentication, and no target audience."
            )
            at.button(key="critique_project_btn").click()
            at.run()
            self.assertEqual(len(at.exception), 0)
            self.assertEqual(len(at.session_state["history"]), 2)
            self.assertEqual(at.session_state["history"][1]["type"], "Project")
            self.assertEqual(at.session_state["history"][1]["verdict"], "KILL")
            self.assertTrue(any("KILL verdict" in w.value for w in at.warning))

            # Inspect previous Idea evaluation without calling engine again
            with patch("ekai_core.engine.evaluate_engineering_project") as spy_eval:
                at.sidebar.button(key="hist_btn_0").click()
                at.run()
                spy_eval.assert_not_called()
            self.assertEqual(len(at.exception), 0)
            self.assertTrue(any("saved Idea evaluation #1" in c.value for c in at.caption))

    def test_streamlit_offline_toggle_makes_zero_provider_calls(self) -> None:
        with patch("ekai_core.engine.GeminiProvider") as spy_gemini:
            at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=15)
            at.run()
            at.sidebar.toggle[0].set_value(False)
            at.run()
            at.text_area(key="idea_input").input("Build an AI agent to manage Kubernetes clusters")
            at.button(key="evaluate_idea_btn").click()
            at.run()
            spy_gemini.assert_not_called()
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(at.session_state["history"][0]["verdict"], "PIVOT")
        self.assertEqual(at.session_state["history"][0]["execution_mode"], "deterministic_fallback")

    def test_streamlit_mocked_gemini_and_partial_fallback_banners(self) -> None:
        sample_live = evaluate_engineering_project(
            "Build a CLI tool in Python for DevOps engineers to scan Dockerfiles with unit tests.",
            use_default_provider=False,
        ).model_copy(update={"execution_mode": "gemini", "provider_name": "gemini", "model_name": "gemini-3.5-flash-lite"})

        with patch("ekai_core.engine.evaluate_engineering_project", return_value=sample_live):
            at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=15)
            at.run()
            at.text_area(key="idea_input").input("Test live idea")
            at.button(key="evaluate_idea_btn").click()
            at.run()
            self.assertEqual(len(at.exception), 0)
            self.assertTrue(any("Gemini Live" in s.value for s in at.success))

        sample_partial = sample_live.model_copy(update={"execution_mode": "partial_fallback"})
        with patch("ekai_core.engine.evaluate_engineering_project", return_value=sample_partial):
            at2 = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=15)
            at2.run()
            at2.text_area(key="idea_input").input("Test partial idea")
            at2.button(key="evaluate_idea_btn").click()
            at2.run()
            self.assertEqual(len(at2.exception), 0)
            self.assertTrue(any("Partial Fallback" in w.value for w in at2.warning))


if __name__ == "__main__":
    unittest.main()
