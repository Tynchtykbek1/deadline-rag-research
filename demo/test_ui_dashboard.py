"""Exercise the CLI adapter, saved datasets and the optional Streamlit UI."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research_ui import benchmarks, dataset, live

UNAVAILABLE_OLLAMA = "http://127.0.0.1:1"
UI_INSTALLED = all(importlib.util.find_spec(name) for name in ("streamlit", "plotly"))


class BenchmarkDataTest(unittest.TestCase):
    def test_all_retrieval_tables(self):
        test, dev, hierarchy = [benchmarks.load_retrieval(study) for study in benchmarks.RETRIEVAL]
        self.assertEqual(len(test), 5)
        self.assertEqual(len(dev), 4)
        self.assertEqual(len(hierarchy), 2)
        self.assertEqual(test[0]["method"], "Flat BM25")
        self.assertEqual(test[0]["recall@1"], 0.4)
        self.assertEqual(hierarchy[0]["mean_eligible_documents"], 3000)
        self.assertLess(hierarchy[1]["mean_eligible_documents"], 3000)

    def test_deadline_tables_keep_experimental_conditions_separate(self):
        cold = benchmarks.load_cold()
        warm = benchmarks.load_warm()
        timings = benchmarks.load_warm_timings()
        self.assertEqual(len(cold), 12)
        self.assertEqual(sum(row["deadline_met"] for row in cold), 8)
        self.assertEqual(sum(row["n"] for row in warm), 24)
        self.assertEqual(sum(row["late"] for row in warm), 24)
        self.assertEqual(sum(row["sources_only"] for row in warm), 24)
        self.assertEqual(len(timings), 24)
        self.assertTrue(all(row["publication_ms"] > row["internal_return_ms"] for row in timings))

    def test_incomplete_table_reports_missing_columns(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / benchmarks.COLD
            path.parent.mkdir(parents=True)
            path.write_text("query_id\nexample\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing columns"):
                benchmarks.load_cold(folder)

    def test_processed_records_link_to_corpus_query_and_qrel(self):
        explorer = dataset.load_explorer()
        dev, test = explorer["splits"].values()
        self.assertEqual((explorer["records"], explorer["documents"]), (3000, 3000))
        self.assertEqual((dev["queries"], test["queries"]), (602, 2398))
        self.assertEqual((len(dev["topics"]), len(test["topics"])), (212, 848))
        self.assertFalse(set(dev["topics"]) & set(test["topics"]))
        for split in (dev, test):
            self.assertEqual(split["qrels"], split["queries"])
            for entries in split["topics"].values():
                for item in entries:
                    self.assertIn(item["record"]["id"], item["document"]["source_ids"])
                    self.assertEqual(item["record"]["question"], item["query"]["text"])
                    self.assertIn({"query_id": item["query"]["id"], "doc_id": item["document"]["id"], "relevance": 1},
                                  item["qrels"])

    def test_search_space_reduction_requires_a_nonempty_flat_pool(self):
        self.assertIsNone(live.search_space_reduction(0, 0))
        self.assertAlmostEqual(live.search_space_reduction(3000, 14), 0.9953333333)


class LiveCliIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.question = next(iter(live.examples().values()))

    def test_retrieval_only_uses_real_rankings_and_unique_output_paths(self):
        docs = live.corpus()
        flat, scoped = live.compare_retrieval(self.question)
        self.assertNotEqual(flat["path"], scoped["path"])
        self.assertEqual(flat["query"], scoped["query"])
        self.assertTrue(flat["path"].startswith(".cache/ui-runs/"))
        parameters = []
        for run in (flat, scoped):
            ranking = live.retrieval_snapshots(run)["Returned ranking"]
            self.assertTrue(ranking["results"])
            self.assertGreater(ranking["retrieval_ms"], 0)
            self.assertTrue(all(row["doc_id"] in docs and row["score"] > 0 for row in ranking["results"]))
            config = live.read_json(live.ROOT / run["path"] / "cli" / "manifest.json")["config"]
            parameters.append((config["query"], config["topic_k"], config["candidate_k"]))
        self.assertEqual(parameters[0], parameters[1])
        self.assertEqual(flat["result"]["eligible_document_count"], len(docs))
        self.assertEqual(flat["result"]["selected_topics"], [])
        self.assertLess(scoped["result"]["eligible_document_count"], len(docs))
        self.assertTrue(scoped["result"]["selected_topics"])

    def test_ollama_unavailable_retains_evidence(self):
        status, _ = live.probe_ollama(UNAVAILABLE_OLLAMA)
        self.assertFalse(status["server_available"])
        for mode, expected in (("Standard local RAG", ["flat", "flat"]),
                               ("Progressive deadline-aware RAG", ["flat", "hierarchical"])):
            with self.subTest(mode=mode):
                run = live.run_experiment(mode, self.question, 5, base_url=UNAVAILABLE_OLLAMA)
                result = run["result"]
                self.assertEqual(result["output_type"], "evidence")
                self.assertEqual(result["status"], "ollama_error")
                self.assertTrue(result["evidence"])
                self.assertTrue(result["generation_stage_attempted"])
                self.assertGreater(result["time_to_first_evidence_ms"], 0)
                self.assertGreaterEqual(result["actual_return_ms"], result["time_to_first_evidence_ms"])
                self.assertFalse(result["timed_out"])
                self.assertEqual([row["mode"] for row in live.retrieval_snapshots(run).values()], expected)

    def test_progressive_fallback_without_positive_evidence(self):
        run = live.run_experiment("Progressive deadline-aware RAG", "?!", 3)
        self.assertEqual(run["result"]["output_type"], "fallback")
        self.assertIsNone(run["result"]["time_to_first_evidence_ms"])
        self.assertFalse(run["result"]["generation_stage_attempted"])


@unittest.skipUnless(UI_INSTALLED, "Install requirements-ui.txt to run Streamlit AppTest")
class StreamlitIntegrationTest(unittest.TestCase):
    def setUp(self):
        from streamlit.testing.v1 import AppTest

        self.app = AppTest.from_file(str(live.ROOT / "demo" / "ui_dashboard.py"), default_timeout=45).run()
        self.assertFalse(self.app.exception)

    def navigate(self, page):
        self.app.sidebar.radio[0].set_value(page).run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.title[0].value, page)

    def test_architecture_default_and_embedded_dataset_explorer(self):
        self.assertEqual(self.app.title[0].value, "Architecture")
        self.assertEqual(self.app.sidebar.radio[0].options, ["Architecture", "Experiments", "Live Demo"])
        charts = self.app.get("plotly_chart")
        self.assertEqual(len(charts), 1)
        chart = json.loads(charts[0].proto.spec)
        self.assertEqual(chart["layout"]["clickmode"], "event+select")
        lanes = {trace["name"]: set(trace["customdata"])
                 for trace in chart["data"] if "customdata" in trace}
        self.assertEqual(set(lanes), {"Benchmark Preparation", "Offline Retrieval Experiments",
                                      "Live Deadline-Aware RAG"})
        self.assertIn("qrels", lanes["Benchmark Preparation"])
        self.assertIn("rerank", lanes["Offline Retrieval Experiments"])
        self.assertTrue({"query", "supervisor", "snapshots", "alternative"} <= lanes["Live Deadline-Aware RAG"])
        self.assertTrue(all(trace["type"] == "bar" and trace["marker"]["cornerradius"] > 0
                            for trace in chart["data"]))
        links = {shape["name"] for shape in chart["layout"]["shapes"] if shape["type"] == "path"}
        self.assertEqual({link for link in links if link.startswith("qrels ->")}, {"qrels -> evaluation"})
        self.assertTrue({f"{method} -> evaluation"
                         for method in ("bm25", "dense", "hybrid", "rerank", "hierarchy")} <= links)
        self.assertTrue({"bm25 -> hybrid", "dense -> hybrid", "hybrid -> rerank",
                         "supervisor -> worker", "worker -> snapshots", "snapshots -> supervisor",
                         "supervisor -> alternative", "alternative -> output"} <= links)
        self.assertEqual([tab.label for tab in self.app.tabs], [
            "Original QA", "Corpus document", "Benchmark query", "Qrel",
        ])
        self.app.selectbox(key="dataset_split").select("Held-out test").run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.dataframe[0].value["Queries"].tolist(), [602, 2398])
        self.assertEqual(self.app.dataframe[1].value["relevance"].tolist(), [1])
        self.app.selectbox(key="architecture_component").select("rerank").run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.subheader[0].value, "Cross-encoder Reranking")
        self.assertEqual(self.app.metric[0].value, "0.931")

    def test_architecture_selection_callback_updates_inspector(self):
        from research_ui import architecture_page

        state = {architecture_page.CHART_KEY: {"selection": {"points": [{"customdata": "supervisor"}]}}}
        with patch.object(architecture_page.st, "session_state", state):
            architecture_page.select_graph_component()
        self.assertEqual(state[architecture_page.INSPECTOR_KEY], "supervisor")

    def test_side_by_side_retrieval_comparison(self):
        self.navigate("Experiments")
        self.app.radio(key="experiment_view").set_value("Flat vs hierarchical").run()
        self.app.button(key="compare").click().run()
        self.assertFalse(self.app.exception)
        metrics = {entry.label: entry.value for entry in self.app.metric}
        self.assertEqual(metrics["Search space reduction"], "99.5%")
        self.assertEqual(len([entry for entry in self.app.metric if entry.label == "Retrieval latency"]), 2)
        chart = json.loads(self.app.get("plotly_chart")[0].proto.spec)
        self.assertEqual([series["x"] for series in chart["data"]], [[3000, 50], [14, 14]])
        chart = json.loads(self.app.get("plotly_chart")[1].proto.spec)
        runs = self.app.session_state["comparison_runs"]
        self.assertEqual(chart["data"][0]["x"], [run["result"]["retrieval_ms"] for run in runs])

    def test_live_controls_and_unavailable_ollama(self):
        self.navigate("Live Demo")
        for label in ("Flat BM25", "Hierarchical BM25"):
            with self.subTest(mode=label):
                self.app.selectbox(key="live_mode").select(label)
                self.app.button(key="run_live").click().run()
                self.assertFalse(self.app.exception)
                self.assertEqual(self.app.subheader[0].value, "Ranked sources")
                self.assertTrue(any(item.value == "Not applicable" for item in self.app.caption))
        probe = live.probe_ollama
        with patch.object(live, "probe_ollama", side_effect=lambda: probe(UNAVAILABLE_OLLAMA)):
            self.app.button(key="probe").click().run()
        self.assertFalse(self.app.exception)
        self.assertTrue(any("Ollama unavailable" in message.value for message in self.app.warning))

    def test_live_deadline_timeline_uses_only_recorded_events(self):
        self.navigate("Live Demo")
        self.app.selectbox(key="live_mode").select("Progressive deadline-aware RAG")
        run = live.run_experiment
        with patch.object(live, "run_experiment",
                          side_effect=lambda mode, query, budget: run(mode, query, budget, base_url=UNAVAILABLE_OLLAMA)):
            self.app.button(key="run_live").click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.subheader[0].value, "Evidence only")
        self.assertTrue(any("Deadline outcome" in item.value for item in self.app.caption))
        self.assertTrue(any("Attempted" in card.value for card in self.app.markdown))
        result = self.app.session_state["last_run"]["result"]
        timeline = json.loads(self.app.get("plotly_chart")[0].proto.spec)
        self.assertEqual([row["x"][0] for row in timeline["data"] if row["mode"] == "markers"],
                         [result["time_to_first_evidence_ms"], result["actual_return_ms"], 5000])

        self.app.text_area(key="live_question").set_value("?!")
        self.app.button(key="run_live").click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.subheader[0].value, "Fallback")
        timeline = json.loads(self.app.get("plotly_chart")[0].proto.spec)
        self.assertFalse(any("First evidence observed" in row["y"] for row in timeline["data"]))

    def test_timeline_shades_recorded_overshoot(self):
        from research_ui.timeline import timeline_figure

        result = {"requested_deadline_s": 1, "actual_return_ms": 1003.2,
                  "time_to_first_evidence_ms": None, "overshoot_ms": 3.2}
        figure = timeline_figure(result)
        self.assertEqual((figure.layout.shapes[0].x0, figure.layout.shapes[0].x1), (1000, 1003.2))
        self.assertEqual([trace.x[0] for trace in figure.data if trace.mode == "markers"], [1003.2, 1000])

    def test_answer_display_uses_citations_from_saved_result(self):
        self.navigate("Live Demo")
        base = live.ROOT / "results/final/study3"
        result = live.read_json(base / "q_0000612-2.generation.json")["result"]
        early = live.read_json(base / "q_0000612-2.early.json")
        self.app.session_state["last_run"] = {
            "mode": "Standard local RAG", "query": result["query"], "path": "test-saved-answer",
            "result": result, "early": early,
        }
        self.app.run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.subheader[0].value, "Generated answer")
        self.assertTrue(any(item.value == "Cited sources · S2, S3" for item in self.app.caption))
        self.assertTrue(any(item.label.startswith("[S2]") for item in self.app.expander))

    def test_historical_experiment_views(self):
        self.navigate("Experiments")
        self.assertEqual(self.app.selectbox(key="benchmark_metric").value, "nDCG")
        self.assertEqual(self.app.selectbox(key="benchmark_split").value, next(iter(benchmarks.RETRIEVAL)))
        self.assertEqual(self.app.select_slider[0].value, 10)
        self.assertEqual(len(self.app.get("plotly_chart")), 2)
        chart = json.loads(self.app.get("plotly_chart")[1].proto.spec)
        self.assertEqual(chart["layout"]["yaxis"]["range"], [0, 1])
        self.assertEqual(chart["layout"]["xaxis"]["type"], "log")
        for study in benchmarks.RETRIEVAL:
            self.app.selectbox(key="benchmark_split").select(study).run()
            self.assertFalse(self.app.exception)
        self.app.radio(key="experiment_view").set_value("Deadline studies").run()
        self.assertFalse(self.app.exception)
        self.assertEqual(len(self.app.get("plotly_chart")), 3)
        self.app.radio(key="deadline_condition").set_value("Paired warm").run()
        self.assertFalse(self.app.exception)
        self.assertEqual(len(self.app.get("plotly_chart")), 3)
