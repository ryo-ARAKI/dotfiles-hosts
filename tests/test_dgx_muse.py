from concurrent.futures import ThreadPoolExecutor
import contextlib
from datetime import datetime, timezone
import copy
import importlib.machinery
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
loader = importlib.machinery.SourceFileLoader("muse", str(ROOT / "bin/dgx-muse"))
spec = importlib.util.spec_from_loader(loader.name, loader)
muse = importlib.util.module_from_spec(spec)
loader.exec_module(muse)


class MuseTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.patch("LOCK_DIR", root)
        self.patch("BASE", root)
        for folder, rev in muse.REVISIONS.items():
            (root / folder).mkdir()
            (root / folder / "revision.txt").write_text(rev)
        self.patch("available_gib", lambda: 110)
        self.calls = []
        self.container = None
        self.loaded = []
        self.port = ""
        self.runners = ""
        self.ready = True
        self.patch("run", self.run_command)
        self.patch("get", self.get)

    def patch(self, name, value):
        p = patch.object(muse, name, value)
        self.addCleanup(p.stop)
        return p.start()

    def get(self, path):
        if path == "/api/ps":
            return {"models": [{"name": name, "runner": "llamacpp"} for name in self.loaded]}
        if not self.ready:
            raise ConnectionRefusedError()
        if path == "/health":
            return None
        self.assertEqual(path, "/v1/models")
        return {"data": [{"id": "glimmer"}]}

    def run_command(self, *args):
        self.calls.append(args)
        if args[0] == "ps":
            return self.runners
        if args[0] == "ss":
            return self.port
        if args[:2] == ("docker", "ps"):
            return self.container["Id"] if self.container else ""
        if args[:2] == ("docker", "inspect"):
            self.assertEqual(args[-1], self.container["Id"])
            if "--format" in args:
                return datetime.now(timezone.utc).isoformat()
            return json.dumps([self.container])
        if args[:2] == ("docker", "run"):
            self.assertIsNone(self.container, "duplicate launch")
            self.assertIn("--pull=never", args)
            self.assertIn("127.0.0.1:18432:8000", args)
            self.assertIn(muse.IMAGE, args)
            self.assertIn("--enable-auto-tool-choice", args)
            self.assertIn("muse_glimmer", args)
            mounts = []
            for i, opt in enumerate(args):
                if opt == "--mount":
                    fields = args[i + 1].split(",")
                    self.assertIn("readonly", fields)
                    mounts.append(dict(Type="bind", Source=fields[1][4:], Destination=fields[2][4:], RW=False))
            self.assertEqual({m["Destination"] for m in mounts}, {"/model", "/draft"})
            bindings = {"8000/tcp": [{"HostIp": "127.0.0.1", "HostPort": "18432"}]}
            self.container = {
                "Id": "a" * 64, "Name": "/" + muse.NAME, "Image": muse.IMAGE.split("@")[1],
                "Config": {"Image": muse.IMAGE, "Entrypoint": ["vllm", "serve"],
                           "Cmd": list(args[args.index(muse.IMAGE) + 1:]),
                           "Labels": dict(args[i+1].split("=", 1) for i, a in enumerate(args) if a == "--label")},
                "Mounts": mounts, "State": {"Status": "running", "Running": True},
                "HostConfig": {"PortBindings": bindings, "NetworkMode": "bridge"},
                "NetworkSettings": {"Ports": copy.deepcopy(bindings)},
            }
            self.port = "LISTEN 0 4096 127.0.0.1:18432 0.0.0.0:*"
            return self.container["Id"]
        if args[:2] == ("docker", "stop"):
            self.assertEqual(args[-1], self.container["Id"])
            self.port, self.container = "", None
            return args[-1]
        if args == ("ollama", "stop", muse.BF16):
            self.loaded.remove(muse.BF16)
            return ""
        self.fail(args)

    def test_manifest(self):
        self.assertIn("bin/dgx-muse\t~/.local/bin/dgx-muse\t0755\tremote",
                      (ROOT / "manifest/dgx.tsv").read_text().splitlines())

    def test_cold_start_reuse_and_safe_stop(self):
        with muse.reserve("nvfp4") as first, muse.reserve("nvfp4") as second:
            self.assertEqual(first, second)
            self.assertEqual(sum(c[:2] == ("docker", "run") for c in self.calls), 1)
            with self.assertRaises(muse.Error):
                muse.stop("nvfp4")
        with self.assertRaisesRegex(muse.Error, "stop --nvfp4"):
            with muse.reserve("bf16"):
                self.fail()
        muse.stop("nvfp4")
        muse.stop("nvfp4")
        self.assertEqual(sum(c[:2] == ("docker", "stop") for c in self.calls), 1)

    def test_concurrent_sessions_share_one_cold_start(self):
        joined = threading.Barrier(3, timeout=4)

        def session(_):
            with muse.reserve("nvfp4") as cid:
                joined.wait()
                self.assertTrue(muse.busy("nvfp4"))
                return cid

        with ThreadPoolExecutor(max_workers=3) as pool:
            self.assertEqual(len(set(pool.map(session, range(3)))), 1)
        self.assertEqual(sum(c[:2] == ("docker", "run") for c in self.calls), 1)
        self.assertFalse(muse.busy("nvfp4"))

    def test_memory_limits_for_cold_ollama_only(self):
        self.patch("available_gib", lambda: 12)
        with self.assertRaisesRegex(muse.Error, "GiB"):
            muse.check_int4()
        with self.assertRaisesRegex(muse.Error, "GiB"):
            with muse.reserve("bf16"):
                self.fail()
        self.loaded = ["muse-glimmer-1.5:30b"]
        muse.check_int4()
        self.loaded = [muse.BF16]
        with muse.reserve("bf16"):
            pass

    def test_unloaded_bf16_lease_then_residual_and_switch(self):
        with muse.reserve("bf16"), muse.reserve("bf16"):
            with self.assertRaisesRegex(muse.Error, "stop --bf16"):
                with muse.reserve("nvfp4"):
                    self.fail()
            self.loaded = [muse.BF16, "other"]
            with self.assertRaises(muse.Error):
                muse.stop("bf16")
        with self.assertRaisesRegex(muse.Error, "stop --bf16"):
            with muse.reserve("nvfp4"):
                self.fail()
        self.assertIsNone(self.container)
        muse.stop("bf16")
        muse.stop("bf16")
        self.assertEqual(self.loaded, ["other"])
        with muse.reserve("nvfp4"):
            pass

    def test_starting_status_conflict_and_disconnected_waiter(self):
        self.ready = False
        with muse.reserve("nvfp4") as cid:
            with contextlib.redirect_stdout(io.StringIO()) as out:
                muse.status()
            self.assertIn("starting", out.getvalue())
            self.assertIn("busy", out.getvalue())
            with self.assertRaises(muse.Error):
                with muse.reserve("bf16"):
                    self.fail()
            with self.assertRaisesRegex(muse.Error, "logs"):
                muse.wait_ready(cid, timeout=0)
            with patch.object(muse, "disconnected", return_value=True):
                with self.assertRaises(muse.Error):
                    muse.wait_ready(cid)
        self.ready = True
        with muse.reserve("nvfp4") as retry:
            muse.wait_ready(retry)
        self.assertEqual(cid, retry)

    def test_failed_server_must_not_be_replaced_under_a_waiter(self):
        with muse.reserve("nvfp4") as cid:
            self.container, self.port = None, ""
            with self.assertRaisesRegex(muse.Error, "logs"):
                muse.wait_ready(cid)
            with self.assertRaises(muse.Error):
                with muse.reserve("nvfp4"):
                    self.fail()
        with muse.reserve("nvfp4"):
            pass
        self.assertEqual(sum(c[:2] == ("docker", "run") for c in self.calls), 2)

    def test_unknown_occupant_or_insufficient_memory(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            muse.status()
        self.assertIn("stopped", out.getvalue())
        self.port = "LISTEN 0 10 0.0.0.0:18432 0.0.0.0:*"
        for mode in ("bf16", "nvfp4"):
            with self.assertRaises(muse.Error):
                with muse.reserve(mode):
                    self.fail()
        with self.assertRaises(muse.Error):
            muse.stop("nvfp4")
        self.port = ""
        self.patch("available_gib", lambda: 40)
        with self.assertRaises(muse.Error):
            with muse.reserve("nvfp4"):
                self.fail()
        self.assertIsNone(self.container)

    def test_bad_identity_blocks_reuse_and_stop(self):
        with muse.reserve("nvfp4"):
            pass
        good = self.container
        for field, bad in [
            (("Name",), "/other"), (("Id",), "short"), (("Image",), "other"),
            (("Config", "Labels"), {}), (("Config", "Image"), "other"),
            (("Config", "Cmd"), []), (("Mounts", 0, "RW"), True),
            (("Mounts", 1, "Source"), "/other"), (("HostConfig", "PortBindings"), {}),
            (("NetworkSettings", "Ports", "8000/tcp", 0, "HostIp"), "0.0.0.0"),
            (("State", "Status"), "exited"),
        ]:
            with self.subTest(field=field):
                self.container = copy.deepcopy(good)
                entry = self.container
                for name in field[:-1]:
                    entry = entry[name]
                entry[field[-1]] = bad
                with self.assertRaises(muse.Error):
                    muse.stop("nvfp4")
                with self.assertRaises(muse.Error):
                    with muse.reserve("nvfp4"):
                        self.fail()
        self.container = good
        (muse.BASE / "nvfp4/revision.txt").write_text("changed")
        with self.assertRaises(muse.Error):
            muse.stop("nvfp4")
        self.assertFalse(any(c[:2] == ("docker", "stop") for c in self.calls))

    def test_docker_or_ollama_failure(self):
        with patch.object(muse, "run", side_effect=muse.Error("docker")):
            for mode in ("bf16", "nvfp4"):
                with self.assertRaises(muse.Error):
                    with muse.reserve(mode):
                        self.fail()
        with patch.object(muse, "get", return_value={"models": [{}]}):
            with self.assertRaises(muse.Error):
                with muse.reserve("nvfp4"):
                    self.fail()
            with self.assertRaises(muse.Error):
                muse.stop("bf16")
        self.assertIsNone(self.container)

    def test_missing_lease_while_ollama_is_still_loading(self):
        self.runners = "/usr/local/lib/ollama/llama-server --model /blob --port 10000"
        with self.assertRaisesRegex(muse.Error, "loading"):
            with muse.reserve("nvfp4"):
                self.fail()
        with self.assertRaises(muse.Error):
            muse.stop("bf16")
        self.assertIsNone(self.container)
        self.loaded = ["muse-glimmer-1.5:30b"]
        with muse.reserve("nvfp4"):
            pass

    def test_old_unhealthy_server_is_not_reported_as_preparing(self):
        with muse.reserve("nvfp4"):
            pass
        self.ready = False
        with patch.object(muse, "startup_expired", return_value=True):
            with self.assertRaisesRegex(muse.Error, "logs"):
                muse.status()

    def test_wrong_served_model(self):
        with muse.reserve("nvfp4") as cid:
            with patch.object(muse, "get", return_value={"data": [{"id": "other"}]}):
                with self.assertRaises(muse.Error):
                    muse.wait_ready(cid)
