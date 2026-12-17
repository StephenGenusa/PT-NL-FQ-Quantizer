"""Run settings the owner chose (2026-11-26) are the defaults, and calibration drops repositories shared with the
evaluation benchmarks (paper section 3.1)."""
import json
import tempfile
import unittest
from pathlib import Path


class TestSettings(unittest.TestCase):
    def test_defaults(self):
        from nariq.encode import gradpass, tune
        from nariq.encode.calibgen import gen_general, to_calib
        req = ["--model", "m", "--calib", "c", "--work", "w", "--assignment", "a"]
        t = tune.parser().parse_args(["tune", *req])
        self.assertEqual((t.epochs, t.accum, t.max_tokens), (2, 2, 0))
        g = gradpass.parser().parse_args([*req, "--out", "o"])
        self.assertEqual(g.max_tokens, 0)
        c = to_calib.parser().parse_args(["out.npz", "--logs", "d", "--tokenizer", "t"])
        self.assertEqual(c.max_len, 0)
        self.assertEqual(Path(c.exclude_repos).name, "benchmark_repos.txt")
        gg = gen_general.parser().parse_args(["generate", "--prompts", "p", "--logs", "l"])
        self.assertEqual(gg.max_tokens, 8192)

    def test_benchmark_repositories_are_listed(self):
        from nariq.encode.calibgen import to_calib
        repos = to_calib.load_repos(to_calib.BENCHMARK_REPOS)
        self.assertEqual(len(repos), 91 + 11)  # DeepSWE v1.1 @ 0b9fabb, SWE-bench Pro (public set)
        self.assertIn("abs-lang/abs", repos)
        self.assertIn("ansible/ansible", repos)

    def test_shared_repositories_are_dropped(self):
        from nariq.encode.calibgen import to_calib
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "sessions").mkdir()
            done = [{"name": "Masterminds__squirrel.1ded5784.x", "session": "a" * 16},
                    {"name": "Abs-Lang__abs.123.y", "session": "b" * 16}]
            (d / "done.jsonl").write_text("".join(json.dumps(r) + "\n" for r in done))
            for r in done:
                (d / "sessions" / f"{r['session']}.jsonl").write_text("{}\n")
            (d / "g-0123.jsonl").write_text("{}\n")
            kept = to_calib.sessions(d, exclude={"abs-lang/abs"})
        self.assertEqual(sorted(g for _, g, _ in kept), ["Masterminds__squirrel", "general:0123"])

    def test_cloud_run_all_commands_parse(self):
        import importlib
        import os
        import shlex
        import subprocess
        run_all = Path(__file__).resolve().parents[1] / "cloud" / "run_all.sh"
        repo = Path(__file__).resolve().parents[3]
        self.assertIn('rm -rf "$MERGED"', run_all.read_text())
        with tempfile.TemporaryDirectory() as d:
            Path(d, "env.sh").write_text(
                f"export REPO={repo} WORK={d} PY=/py RELEASE_BIN=/rel BASE=/b LORA=/l\n"
            )
            env = {**os.environ, "DRY": "1", "BPWS": "3.0 2.5 2.0"}
            env.pop("MAX_LEN", None)
            env.pop("MAX_TOKENS", None)
            out = subprocess.check_output(["bash", str(run_all), d], text=True, env=env)
        seen = set()
        for line in out.splitlines():
            toks = shlex.split(line)
            if len(toks) < 4 or toks[1:3] != ["/py", "-m"] or not toks[3].startswith("nariq.encode."):
                continue
            mod_name, args = toks[3], toks[4:]
            mod = importlib.import_module(mod_name)
            p = mod.parser("init") if mod_name == "nariq.encode.alloc" and args[:1] == ["init"] else mod.parser()
            p.allow_abbrev = False
            parsed = p.parse_args(args)
            if mod_name == "nariq.encode.calibgen.to_calib":
                self.assertGreaterEqual(parsed.max_len, 98304)
            if mod_name in ("nariq.encode.gradpass", "nariq.encode.tune") and getattr(parsed, "cmd", "tune") == "tune":
                self.assertEqual(parsed.max_tokens, 0)
            seen.add(mod_name)
        self.assertGreaterEqual(len(seen), 15, seen)


if __name__ == "__main__":
    unittest.main()
