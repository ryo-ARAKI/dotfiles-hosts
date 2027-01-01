from concurrent.futures import ThreadPoolExecutor
import contextlib
from datetime import datetime, timedelta, timezone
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


def ollama_model(name):
    return {"name": name, "runner": "llamacpp"}


def running_container():
    bindings = {"8000/tcp": [{"HostIp": "127.0.0.1", "HostPort": "18432"}]}
    return {
        "Id": "a" * 64, "Name": "/" + muse.NAME, "Image": muse.IMAGE.split("@")[1],
        "Config": {"Image": muse.IMAGE, "Entrypoint": ["vllm", "serve"],
                   "Cmd": muse.ARGS.copy(), "Labels": muse.LABELS.copy()},
        "Mounts": [
            dict(Type="bind", Source=str(muse.BASE / "nvfp4"), Destination="/model", RW=False),
            dict(Type="bind", Source=str(muse.BASE / "nvfp4-assistant"), Destination="/draft", RW=False),
        ],
        "State": {"Status": "running", "Running": True},
        "HostConfig": {"PortBindings": bindings, "NetworkMode": "bridge"},
        "NetworkSettings": {"Ports": copy.deepcopy(bindings)},
    }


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
        self.docker_unavailable = False
        self.started_at = datetime.now(timezone.utc)
        self.served_model = "glimmer"
        self.models = []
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
            return {"models": self.models}
        if not self.ready:
            raise ConnectionRefusedError()
        if path == "/health":
            return None
        self.assertEqual(path, "/v1/models")
        return {"data": [{"id": self.served_model}]}

    def run_command(self, *args):
        self.calls.append(args)
        if args[0] == "ps":
            return self.runners
        if args[0] == "ss":
            return self.port
        if args[:2] == ("docker", "ps"):
            if self.docker_unavailable:
                raise muse.Error("docker ps unavailable")
            return self.container["Id"] if self.container else ""
        if args[:2] == ("docker", "inspect"):
            self.assertEqual(args[-1], self.container["Id"])
            if "--format" in args:
                self.assertEqual(args[args.index("--format") + 1], "{{.State.StartedAt}}")
                return self.started_at.isoformat()
            return json.dumps([self.container])
        if args[:2] == ("docker", "run"):
            self.assertIsNone(self.container, "duplicate launch")
            self.container = running_container()
            self.port = "LISTEN 0 4096 127.0.0.1:18432 0.0.0.0:*"
            return self.container["Id"]
        if args[:2] == ("docker", "stop"):
            self.assertEqual(args[-1], self.container["Id"])
            self.port, self.container = "", None
            return args[-1]
        if args == ("ollama", "stop", muse.BF16):
            self.models.remove(ollama_model(muse.BF16))
            return ""
        self.fail(args)

    def docker_calls(self, action):
        return [args[2:] for args in self.calls if args[:2] == ("docker", action)]

    def assert_reservation_refused(self, mode, reason):
        with self.assertRaisesRegex(muse.Error, reason), muse.reserve(mode):
            self.fail(f"unexpected {mode} reservation")

    def test_manifest(self):
        self.assertIn("bin/dgx-muse\t~/.local/bin/dgx-muse\t0755\tremote",
                      (ROOT / "manifest/dgx.tsv").read_text().splitlines())

    def test_cold_start_and_safe_stop(self):
        with muse.reserve("nvfp4") as cid:
            launch, = self.docker_calls("run")
            pairs = list(zip(launch, launch[1:]))
            config = self.container["Config"]
            self.assertIn("--pull=never", launch)
            self.assertIn(("--name", self.container["Name"].lstrip("/")), pairs)
            self.assertEqual([v for k, v in pairs if k in ("-p", "--publish")], ["127.0.0.1:18432:8000"])
            self.assertCountEqual([v for k, v in pairs if k == "--label"],
                                  [f"{k}={v}" for k, v in config["Labels"].items()])
            self.assertCountEqual(
                [set(v.split(",")) for k, v in pairs if k == "--mount"],
                [{"type=bind", f"src={m['Source']}", f"dst={m['Destination']}", "readonly"}
                 for m in self.container["Mounts"]],
            )
            self.assertRegex(config["Image"], r"@sha256:[0-9a-f]{64}$")
            self.assertIn(config["Image"], launch)
            self.assertEqual(list(launch[launch.index(config["Image"]) + 1:]), config["Cmd"])
            self.assertIn("--enable-auto-tool-choice", launch)
            self.assertIn(("--tool-call-parser", "muse_glimmer"), pairs)
            with self.assertRaisesRegex(muse.Error, "busy"):
                muse.stop("nvfp4")
        self.assert_reservation_refused("bf16", "stop --nvfp4")
        muse.stop("nvfp4")
        self.assertIsNone(self.container)
        muse.stop("nvfp4")
        self.assertEqual(self.docker_calls("stop"), [(cid,)])

    def test_concurrent_sessions_share_one_cold_start(self):
        joined = threading.Barrier(3, timeout=4)

        def session(_):
            with muse.reserve("nvfp4") as cid:
                joined.wait()
                self.assertTrue(muse.busy("nvfp4"))
                return cid

        with ThreadPoolExecutor(max_workers=3) as pool:
            self.assertEqual(len(set(pool.map(session, range(3)))), 1)
        self.assertEqual(len(self.docker_calls("run")), 1)
        self.assertFalse(muse.busy("nvfp4"))

    def test_memory_limits_for_cold_ollama_only(self):
        self.patch("available_gib", lambda: 12)
        with self.assertRaisesRegex(muse.Error, "GiB"):
            muse.check_int4()
        self.assert_reservation_refused("bf16", "GiB")
        self.models = [ollama_model("muse-glimmer-1.5:30b")]
        muse.check_int4()
        self.models = [ollama_model(muse.BF16)]
        with muse.reserve("bf16"):
            pass

    def test_unloaded_bf16_lease_then_residual_and_switch(self):
        with muse.reserve("bf16"), muse.reserve("bf16"):
            self.assert_reservation_refused("nvfp4", "stop --bf16")
            self.models = [ollama_model(muse.BF16), ollama_model("other")]
            with self.assertRaisesRegex(muse.Error, "busy"):
                muse.stop("bf16")
        self.assert_reservation_refused("nvfp4", "stop --bf16")
        self.assertIsNone(self.container)
        muse.stop("bf16")
        muse.stop("bf16")
        self.assertEqual(self.models, [ollama_model("other")])
        with muse.reserve("nvfp4"):
            pass

    def test_starting_status_conflict_and_disconnected_waiter(self):
        self.ready = False
        with muse.reserve("nvfp4") as cid:
            with contextlib.redirect_stdout(io.StringIO()) as out:
                muse.status()
            self.assertIn("starting", out.getvalue())
            self.assertIn("busy", out.getvalue())
            self.assert_reservation_refused("bf16", "stop --nvfp4")
            with self.assertRaisesRegex(muse.Error, "logs"):
                muse.wait_ready(cid, timeout=0)
            with patch.object(muse, "disconnected", return_value=True):
                with self.assertRaises(muse.Error):
                    muse.wait_ready(cid)
        self.ready = True
        with muse.reserve("nvfp4") as retry:
            muse.wait_ready(retry)
        self.assertEqual(cid, retry)
        self.assertEqual(len(self.docker_calls("run")), 1)

    def test_failed_server_must_not_be_replaced_under_a_waiter(self):
        with muse.reserve("nvfp4") as cid:
            self.container, self.port = None, ""
            with self.assertRaisesRegex(muse.Error, "logs"):
                muse.wait_ready(cid)
            self.assert_reservation_refused("nvfp4", "disappeared")
        with muse.reserve("nvfp4"):
            pass
        self.assertEqual(len(self.docker_calls("run")), 2)

    def test_unknown_occupant_or_insufficient_memory(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            muse.status()
        self.assertIn("stopped", out.getvalue())
        self.port = "LISTEN 0 10 0.0.0.0:18432 0.0.0.0:*"
        for mode in ("bf16", "nvfp4"):
            self.assert_reservation_refused(mode, "18432")
        with self.assertRaises(muse.Error):
            muse.stop("nvfp4")
        self.port = ""
        self.patch("available_gib", lambda: 40)
        self.assert_reservation_refused("nvfp4", "GiB")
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
                self.assert_reservation_refused("nvfp4", "identity|configuration")
        self.container = good
        (muse.BASE / "nvfp4/revision.txt").write_text("changed")
        with self.assertRaises(muse.Error):
            muse.stop("nvfp4")
        self.assertFalse(self.docker_calls("stop"))

    def test_docker_or_ollama_failure(self):
        self.models = [{}]
        self.assert_reservation_refused("nvfp4", "Ollama")
        with self.assertRaisesRegex(muse.Error, "Ollama"):
            muse.stop("bf16")

        self.models = []
        self.docker_unavailable = True
        for mode in ("bf16", "nvfp4"):
            with self.subTest(mode=mode):
                self.assert_reservation_refused(mode, "docker ps unavailable")
        self.assertFalse(self.docker_calls("run") or self.docker_calls("stop"))
        self.assertFalse(any(c[:2] == ("ollama", "stop") for c in self.calls))

    def test_missing_lease_while_ollama_is_still_loading(self):
        self.runners = "/usr/local/lib/ollama/llama-server --model /blob --port 10000"
        self.assert_reservation_refused("nvfp4", "loading")
        with self.assertRaises(muse.Error):
            muse.stop("bf16")
        self.assertIsNone(self.container)
        self.models = [ollama_model("muse-glimmer-1.5:30b")]
        with muse.reserve("nvfp4"):
            pass

    def test_old_unhealthy_server_is_not_reported_as_preparing(self):
        with muse.reserve("nvfp4"):
            pass
        self.ready = False
        self.started_at -= timedelta(hours=1)
        with self.assertRaisesRegex(muse.Error, "logs"):
            muse.status()

    def test_wrong_served_model(self):
        with muse.reserve("nvfp4") as cid:
            self.served_model = "other"
            with self.assertRaisesRegex(muse.Error, "/v1/models"):
                muse.wait_ready(cid)
