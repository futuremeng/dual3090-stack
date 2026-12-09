import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from stackctl.config import ConfigError, StackConfig, expand_service, window_holds

EXAMPLE = Path(__file__).parent.parent / "examples" / "dual3090.toml"

MINIMAL = """
[cpu]
latency_cpus = "0-15"
batch_cpus = "16-31"

[[service]]
name = "primary"
policy = "always"
start_cmd = "serve-primary"
"""


class TestMonitorConfig(unittest.TestCase):
    def test_defaults(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "stack.toml"
            path.write_text(MINIMAL)
            cfg = StackConfig.load(path)
        self.assertFalse(cfg.monitor.enabled)
        self.assertEqual((cfg.monitor.host, cfg.monitor.port), ("127.0.0.1", 8080))

    def test_enabled_parses(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "stack.toml"
            path.write_text(MINIMAL + '\n[monitor]\nenabled = true\nhost = "0.0.0.0"\nport = 9000\n')
            cfg = StackConfig.load(path)
        self.assertTrue(cfg.monitor.enabled)
        self.assertEqual((cfg.monitor.host, cfg.monitor.port), ("0.0.0.0", 9000))

    def test_bad_port(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "stack.toml"
            path.write_text(MINIMAL + "\n[monitor]\nport = 99999\n")
            with self.assertRaises(ConfigError):
                StackConfig.load(path)


class TestLoad(unittest.TestCase):
    def test_minimal(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "stack.toml"
            path.write_text(MINIMAL)
            cfg = StackConfig.load(path)
        self.assertEqual(len(cfg.services), 1)
        self.assertEqual(cfg.services[0].policy, "always")
        self.assertEqual(cfg.gate_inputs, [])

    def test_example_deployment_parses(self):
        cfg = StackConfig.load(EXAMPLE)
        names = {s.name for s in cfg.services}
        self.assertEqual(names, {"haru", "comfyui", "h3-video-worker", "mineru-popo", "jev-train", "strata", "openmaic"})
        self.assertEqual([s.name for s in cfg.gate_inputs], ["haru"])
        self.assertEqual(cfg.unit_name(cfg.services[4]), "stack-jev-train")

    def test_no_services(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "stack.toml"
            path.write_text("[stack]\nname = 'x'\n")
            with self.assertRaises(ConfigError):
                StackConfig.load(path)

    def test_no_primary(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "stack.toml"
            path.write_text(MINIMAL.replace('policy = "always"', 'policy = "on-demand"'))
            with self.assertRaises(ConfigError):
                StackConfig.load(path)


class TestValidation(unittest.TestCase):
    def _load(self, body: str) -> StackConfig:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "stack.toml"
            path.write_text(MINIMAL + body)
            return StackConfig.load(path)

    def test_bad_policy(self):
        with self.assertRaises(ConfigError):
            self._load('\n[[service]]\nname = "x"\npolicy = "whenever"\n')

    def test_duplicate_name(self):
        with self.assertRaises(ConfigError):
            self._load('\n[[service]]\nname = "primary"\npolicy = "on-demand"\n')

    def test_bad_cpu_tier(self):
        with self.assertRaises(ConfigError):
            self._load('\n[[service]]\nname = "x"\npolicy = "on-demand"\ncpu = "middle"\n')

    def test_nightly_without_windows(self):
        with self.assertRaises(ConfigError):
            self._load('\n[[service]]\nname = "x"\npolicy = "nightly"\nstart_cmd = "train"\n')

    def test_nightly_bad_window(self):
        with self.assertRaises(ConfigError):
            self._load(
                '\n[[service]]\nname = "x"\npolicy = "nightly"\nstart_cmd = "t"\nwindows = ["25:00-26:00"]\n'
            )

    def test_idle_needs_way_to_run(self):
        with self.assertRaises(ConfigError):
            self._load('\n[[service]]\nname = "x"\npolicy = "idle"\n')

    def test_idle_with_both_launcher_and_hooks(self):
        with self.assertRaises(ConfigError):
            self._load(
                '\n[[service]]\nname = "x"\npolicy = "idle"\nstart_cmd = "t"\non_idle = "echo hi"\n'
            )

    def test_shared_without_hooks(self):
        with self.assertRaises(ConfigError):
            self._load('\n[[service]]\nname = "x"\npolicy = "shared"\nstart_cmd = "t"\n')

    def test_dispatch_start_cmd_needs_ready_url(self):
        with self.assertRaises(ConfigError):
            self._load(
                '\n[[service]]\nname = "x"\npolicy = "shared"\nstart_cmd = "t"\n'
                '[service.dispatch]\nkind = "command"\ncmd = "true"\nid_field = "prompt_id"\n'
                'done_url = "http://x/history/{id}"\nstart_cmd = "systemctl --user start x"\n'
            )

    def test_dispatch_ready_timeout_parses(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "stack.toml"
            path.write_text(
                MINIMAL
                + '\n[[service]]\nname = "y"\npolicy = "shared"\nstart_cmd = "t"\non_busy = "free"\n'
                '[service.dispatch]\nkind = "command"\ncmd = "true"\nid_field = "prompt_id"\n'
                'done_url = "http://x/history/{id}"\nstart_cmd = "boot"\nready_url = "http://x/ready"\n'
                'ready_timeout = 900\n[service.serve]\navg_job_seconds = 60\n'
            )
            cfg = StackConfig.load(path)
        spec = [s for s in cfg.services if s.name == "y"][0].dispatch
        self.assertEqual(spec.start_cmd, "boot")
        self.assertEqual(spec.ready_url, "http://x/ready")
        self.assertEqual(spec.ready_timeout, 900.0)

    def test_serve_min_free_gib(self):
        base = ('\n[[service]]\nname = "y"\npolicy = "shared"\nstart_cmd = "t"\non_busy = "free"\n'
                '[service.serve]\nmin_free_gib = {v}\n[service.dispatch]\nkind = "command"\ncmd = "echo"\n')
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "stack.toml"
            path.write_text(MINIMAL + base.format(v="16"))
            cfg = StackConfig.load(path)
        self.assertEqual([s for s in cfg.services if s.name == "y"][0].serve.min_free_gib, 16.0)
        with self.assertRaises(ConfigError):
            self._load(base.format(v="0"))

    def test_serve_min_free_gib_total(self):
        base = ('\n[[service]]\nname = "y"\npolicy = "shared"\nstart_cmd = "t"\non_busy = "free"\n'
                '[service.serve]\nmin_free_gib_total = {v}\n[service.dispatch]\nkind = "command"\ncmd = "echo"\n')
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "stack.toml"
            path.write_text(MINIMAL + base.format(v="48"))
            cfg = StackConfig.load(path)
        spec = [s for s in cfg.services if s.name == "y"][0].serve
        self.assertEqual(spec.min_free_gib_total, 48.0)
        self.assertIsNone(spec.min_free_gib)   # the two rulers stay independent
        with self.assertRaises(ConfigError):
            self._load(base.format(v="0"))

    def test_nightly_pure_reservation(self):
        # windows + vram_gib + gpus is a declaration enough: a nightly that
        # only reserves room needs no launcher
        cfg = self._load('\n[[service]]\nname = "tr"\npolicy = "nightly"\n'
                         'windows = ["01:00-02:00"]\ngpus = "1"\nvram_gib = 12\n')
        s = [x for x in cfg.services if x.name == "tr"][0]
        self.assertIsNone(s.start_cmd)
        # without the reservation ruler, a launcher is still demanded
        with self.assertRaises(ConfigError):
            self._load('\n[[service]]\nname = "tr"\npolicy = "nightly"\n'
                       'windows = ["01:00-02:00"]\n')

    def test_instances_and_port_templating(self):
        cfg = self._load(
            '\n[[service]]\nname = "worker"\npolicy = "shared"\n'
            'start_cmd = "serve --port {port}"\non_busy = "free {instance}"\n'
            'instances = 2\nport_base = 8188\n')
        s = [x for x in cfg.services if x.name == "worker"][0]
        clones = expand_service(s)
        self.assertEqual(len(clones), 2)
        self.assertIn("serve --port 8188", clones[0].start_cmd)
        self.assertIn("serve --port 8189", clones[1].start_cmd)
        self.assertIn("free 1", clones[1].on_busy)
        self.assertEqual(clones[0].unit, "stack-worker-0")
        self.assertEqual(clones[1].unit, "stack-worker-1")
        # one instance is identity: the common path never clones
        one = [x for x in self._load(
            '\n[[service]]\nname = "w1"\npolicy = "shared"\nstart_cmd = "t"\non_busy = "free"\n'
        ).services if x.name == "w1"][0]
        self.assertEqual(expand_service(one), [one])
        # {port} without port_base, and instances = 0, are errors
        with self.assertRaises(ConfigError):
            self._load('\n[[service]]\nname = "w"\npolicy = "shared"\n'
                       'start_cmd = "serve --port {port}"\non_busy = "free"\n')
        with self.assertRaises(ConfigError):
            self._load('\n[[service]]\nname = "w"\npolicy = "shared"\nstart_cmd = "t"\n'
                       'on_busy = "free"\ninstances = 0\n')

    def test_include_fragments(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "services.d").mkdir()
            (d / "stack.toml").write_text(MINIMAL + '\n[include]\ndir = "services.d"\n')
            frag = ('[[service]]\nname = "frag"\npolicy = "on-demand"\nstart_cmd = "t"\n')
            (d / "services.d" / "extra.toml").write_text(frag)
            cfg = StackConfig.load(d / "stack.toml")
            self.assertIn("frag", {s.name for s in cfg.services})
            # a name collision across fragments is an error, not a shadow
            (d / "services.d" / "dupe.toml").write_text(frag)
            with self.assertRaises(ConfigError):
                StackConfig.load(d / "stack.toml")
            # a missing include dir is loud, not silent
            (d / "services.d" / "dupe.toml").unlink()
            (d / "stack.toml").write_text(MINIMAL + '\n[include]\ndir = "nope"\n')
            with self.assertRaises(ConfigError):
                StackConfig.load(d / "stack.toml")

    def test_gpus_auto(self):
        cfg = self._load('\n[[service]]\nname = "x"\npolicy = "on-demand"\nstart_cmd = "t"\ngpus = "auto"\n')
        s = [x for x in cfg.services if x.name == "x"][0]
        self.assertTrue(s.gpus_auto)
        self.assertIsNone(s.gpus)   # auto says nothing about cards; it asks
        # a list entry is not auto: "auto" is a string-only declaration
        with self.assertRaises(ConfigError):
            self._load('\n[[service]]\nname = "x"\npolicy = "on-demand"\nstart_cmd = "t"\ngpus = ["auto"]\n')

    def test_probe_command_requires_cmd(self):
        with self.assertRaises(ConfigError):
            self._load('\n[[service]]\nname = "x"\npolicy = "always"\nstart_cmd = "t"\nbusy_probe = { kind = "command" }\n')

    def test_probe_stdout_gt_malformed(self):
        with self.assertRaises(ConfigError):
            self._load(
                '\n[[service]]\nname = "x"\npolicy = "always"\nstart_cmd = "t"\n'
                'busy_probe = { kind = "command", cmd = "true", busy_when = "stdout-gt:" }\n'
            )

    def test_bad_cpu_list(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "stack.toml"
            path.write_text('[cpu]\nlatency_cpus = "zero-15"\n' + MINIMAL)
            with self.assertRaises(ConfigError):
                StackConfig.load(path)


    def test_serve_idle_unload_parses(self):
        cfg = self._load('\n[[service]]\nname = "backup"\npolicy = "on-demand"\n[service.serve]\nidle_unload_seconds = 60\n[service.dispatch]\nkind = "command"\ncmd = "true"\n')
        self.assertEqual(cfg.services[-1].serve.idle_unload_seconds, 60.0)

    def test_serve_window_parses(self):
        cfg = self._load('\n[[service]]\nname = "night"\npolicy = "on-demand"\n[service.serve]\nwindow = "01:00-08:00"\n[service.dispatch]\nkind = "command"\ncmd = "true"\n')
        self.assertEqual(cfg.services[-1].serve.window, "01:00-08:00")

    def test_window_bad_format_rejected(self):
        for w in ("24:00-08:00", "1-8", "01:70-08:00"):
            with self.assertRaises(ConfigError, msg=w):
                self._load('\n[[service]]\nname = "night"\npolicy = "on-demand"\n[service.serve]\nwindow = "%s"\n[service.dispatch]\nkind = "command"\ncmd = "true"\n' % w)

class TestWindowHolds(unittest.TestCase):
    def test_day_window(self):
        import datetime
        dt = lambda h, m=0: datetime.datetime(2026, 1, 1, h, m)
        self.assertTrue(window_holds("01:00-08:00", dt(3)))
        self.assertFalse(window_holds("01:00-08:00", dt(8)))    # end exclusive
        self.assertFalse(window_holds("01:00-08:00", dt(0)))
        self.assertTrue(window_holds("01:00-08:00", dt(1)))     # start inclusive

    def test_night_window_crosses_midnight(self):
        import datetime
        dt = lambda h: datetime.datetime(2026, 1, 1, h)
        self.assertTrue(window_holds("22:00-06:00", dt(23)))
        self.assertTrue(window_holds("22:00-06:00", dt(5)))
        self.assertFalse(window_holds("22:00-06:00", dt(6)))
        self.assertFalse(window_holds("22:00-06:00", dt(12)))

def _parse_probe(w):
    from stackctl.config import _parse_window
    return _parse_window(w, "window")


class TestDatedWindow(unittest.TestCase):
    """A date-pinned window reserves exactly ONE night; the bare form keeps
    its daily recursion. Midnight-crossing closes on the following day."""

    def test_one_night_only(self):
        from datetime import datetime as dtc
        w = "2026-12-10 22:00-06:00"
        self.assertTrue(window_holds(w, dtc(2026, 12, 10, 23, 0)))    # opens tonight
        self.assertTrue(window_holds(w, dtc(2026, 12, 11, 5, 59)))    # still that night
        self.assertFalse(window_holds(w, dtc(2026, 12, 11, 6, 0)))    # end exclusive
        self.assertFalse(window_holds(w, dtc(2026, 12, 11, 23, 0)))   # next night: gone
        self.assertFalse(window_holds(w, dtc(2026, 12, 9, 23, 0)))    # before: never was

    def test_same_day_no_crossing(self):
        from datetime import datetime as dtc
        w = "2026-12-10 01:00-08:00"
        self.assertTrue(window_holds(w, dtc(2026, 12, 10, 3, 0)))
        self.assertFalse(window_holds(w, dtc(2026, 12, 11, 3, 0)))

    def test_bad_date_is_loud(self):
        with self.assertRaises(ConfigError):
            window_holds("2026-13-45 01:00-02:00", None) if False else _parse_probe("2026-13-45 01:00-02:00")
        # and in config validation
        cfg_load = '\n[[service]]\nname = "n"\npolicy = "nightly"\nwindows = ["2026-02-30 01:00-02:00"]\n'
        from tempfile import TemporaryDirectory as TD
        from pathlib import Path
        with TD() as tmp:
            p = Path(tmp) / "s.toml"
            p.write_text(MINIMAL + cfg_load)
            with self.assertRaises(ConfigError):
                StackConfig.load(p)

    def test_dated_nightly_config_loads(self):
        from tempfile import TemporaryDirectory as TD
        from pathlib import Path
        with TD() as tmp:
            p = Path(tmp) / "s.toml"
            p.write_text(MINIMAL + ('\n[[service]]\nname = "n"\npolicy = "nightly"\n'
                                    'start_cmd = "t"\nwindows = ["2026-12-10 01:00-08:00"]\n'))
            cfg = StackConfig.load(p)
            self.assertEqual([s for s in cfg.services if s.name == "n"][0].windows,
                             ["2026-12-10 01:00-08:00"])
