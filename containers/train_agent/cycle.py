import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

import cyclelib as lib
import screen_review

MODEL = os.environ["SANDBOX_MODEL"]
SERVER = os.environ["ENV_SERVER_URL"].rstrip("/")
TOKEN = os.environ.pop("ENV_SERVER_TOKEN")
GAMES = os.environ["TRAIN_GAMES"].split()
PROMPTS = os.path.join(lib.HERE, "prompts")
AGENT_LOGS = os.path.join(lib.WORK, "agent_logs")
RUN_LOGS = os.path.join(lib.WORK, "logs")
LOG = os.path.join(AGENT_LOGS, "cycle.log")
STOP_FILE = os.path.join(lib.WORK, "STOP")
LAUNCH_NOTE = os.path.join(AGENT_LOGS, "next_prompt_note.md")

STEP_SECONDS = {"start": 600, "check": 240, "conclude": 1800, "deepdive": 2700, "big_identify": 1200,
                "big_solve": 3600, "iteration": 900}
STEP_SECONDS = {step: int(os.environ.get(f"TRAIN_{step.upper()}_SECONDS", seconds))
                for step, seconds in STEP_SECONDS.items()}
WRAP_STEPS = ("conclude", "deepdive", "big_identify", "big_solve", "iteration")
WRAP_SECONDS = int(os.environ.get("TRAIN_WRAP_SECONDS", 300))
ATTEMPTS = 3
ISSUE_STEPS = ("deepdive", "big_solve")
ROUND_GRACE = int(os.environ.get("TRAIN_ROUND_GRACE_SECONDS", 180))
ROUNDS = lib.TESTS_PER_ISSUE + ATTEMPTS
MISSED_CHECKS_END = 2
QUICK_SECONDS = 20
QUICK_EXITS_STOP = 8
RETRY = ("Your record was not accepted yet:\n{errors}\n\nFix exactly these, in the same files, and hand the "
         "record in again with record.py. Do not start the step over.")
WARN_SECONDS = {"start": 120, "check": 70, "conclude": 300, "deepdive": 900, "big_identify": 300,
                "big_solve": 900, "iteration": 180, "wrapup": 90}
WARN_SECONDS = {step: int(os.environ.get(f"TRAIN_{step.upper()}_WARN_SECONDS", seconds))
                for step, seconds in WARN_SECONDS.items()}


def span(seconds):
    seconds = int(seconds)
    return f"{seconds} seconds" if seconds < 120 else f"{round(seconds / 60)} minutes"


class Stop(Exception):
    def __init__(self, reason, status=0):
        super().__init__(reason)
        self.status = status


def log(message):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {message}"
    os.makedirs(AGENT_LOGS, exist_ok=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def server(method, path):
    request = urllib.request.Request(SERVER + path, method=method, headers={"Authorization": "Bearer " + TOKEN})
    try:
        with urllib.request.urlopen(request, timeout=60) as reply:
            return json.loads(reply.read())
    except urllib.error.HTTPError as error:
        return {"error": f"{error.code}"}
    except OSError as error:
        return {"error": str(error)}


def short(game):
    return "".join(c for c in game.replace("pokemon_", "") if c.isalpha())


def prompt(name, **fields):
    with open(os.path.join(PROMPTS, f"{name}.md")) as f:
        text = f.read()
    for key, value in fields.items():
        text = text.replace(f"[[{key}]]", str(value))
    return text


def stop_process(process):
    if process is None or process.poll() is not None:
        return
    for sig, grace in ((signal.SIGINT, 20), (signal.SIGTERM, 10), (signal.SIGKILL, 5)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=grace)
            return
        except subprocess.TimeoutExpired:
            continue


def launch(name, game, start, directory, cwd=None, scene=None):
    os.makedirs(RUN_LOGS, exist_ok=True)
    command = [lib.PYTHON, "run_playthrough.py", "--remote", "--game", game, "--name", name, "--model", MODEL,
               "--vlm_kind", "gateway", "--max_episodes", "100000", "--record_dir", os.path.join(directory, "harness")]
    if start and start != lib.BEGINNING:
        command += ["--start_checkpoint", start]
    if scene:
        command += ["--scene", scene]
    out = open(os.path.join(RUN_LOGS, f"{name}.log"), "ab")
    process = subprocess.Popen(command, cwd=cwd or lib.HARNESS, env=dict(os.environ, ENV_SERVER_TOKEN=TOKEN),
                               stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    out.close()
    return process, " ".join(command)


def spent():
    try:
        with urllib.request.urlopen(os.environ["MODEL_GATEWAY_URL"].rstrip("/") + "/spend", timeout=30) as reply:
            return float(json.loads(reply.read())["spent"])
    except (OSError, ValueError, KeyError):
        return None


BASELINE_TREE = os.path.join(lib.CYCLE, "baseline")
UNTRACKED = ("agent_workspace/envclient.py", "configs/private_vars.yaml", "configs/project_vars.yaml")


def drop_baseline_tree():
    if os.path.isdir(BASELINE_TREE):
        lib.git("worktree", "remove", "--force", BASELINE_TREE, check=False)
    lib.git("worktree", "prune", check=False)


def baseline_tree(sha):
    drop_baseline_tree()
    lib.git("worktree", "add", "--detach", "-f", BASELINE_TREE, sha)
    for path in UNTRACKED:
        source = os.path.join(lib.HARNESS, path)
        if os.path.exists(source):
            os.makedirs(os.path.dirname(os.path.join(BASELINE_TREE, path)), exist_ok=True)
            with open(source, "rb") as f, open(os.path.join(BASELINE_TREE, path), "wb") as g:
                g.write(f.read())
    return BASELINE_TREE


def commit_leftovers(why):
    if lib.dirty():
        lib.git("add", "-A")
        lib.git("commit", "-q", "-m", f"Uncommitted work {why}, committed by the controller")
        log(f"committed uncommitted harness work {why}")


def log_lint(when):
    names = lib.lint()
    if names:
        log(f"undefined names in the harness {when}: {names[:20]}")


def restore_harness(start_sha):
    lib.git("checkout", "--", ".", check=False)
    lib.git("clean", "-fdq", check=False)
    if not lib.git("diff", "--stat", start_sha, "HEAD"):
        return
    made = lib.commits_between(start_sha)
    out = subprocess.run(["git", "-C", lib.HARNESS, "revert", "--no-edit", *reversed(made)], capture_output=True)
    if out.returncode != 0:
        lib.git("revert", "--abort", check=False)
        lib.git("reset", "-q", "--hard", start_sha)
        log(f"reverting {len(made)} commit(s) did not apply; the harness was reset to {start_sha[:10]}")


def bullet(rows):
    return "\n".join(f"- {row}" for row in rows) or "- none"


class Controller:
    def __init__(self):
        for directory in (lib.CYCLE, lib.DRAFTS, lib.STAGED, lib.REQUESTS, lib.REPLIES, lib.PLAYS, lib.TESTS,
                          lib.ITERATIONS, lib.BATTERY, AGENT_LOGS, RUN_LOGS):
            os.makedirs(directory, exist_ok=True)
        self.state = lib.read_json(lib.STATE) or {"cycle": 1, "phase": self.first_phase(), "pid": None, "calls": 0}
        self.context = {}
        self.play = None
        self.test = None
        self.before = None
        self.judged_at = 0
        self.test_stop = False
        self.test_ended_at = None
        self.quick = 0
        self.warning = None

    def first_phase(self):
        return "battery" if lib.BATTERY_EVERY > 0 else "start"

    def save(self):
        lib.write_json(lib.STATE, self.state)

    def set_context(self, **context):
        self.context = context
        lib.write_json(lib.CONTEXT, context)

    @property
    def pid(self):
        return self.state["pid"]

    @property
    def game(self):
        return GAMES[(self.state["cycle"] - 1) % len(GAMES)]

    def play_dir(self, *parts):
        return os.path.join(lib.PLAYS, self.pid, *parts)

    def check_stop(self):
        if os.path.exists(STOP_FILE):
            raise Stop("/work/STOP exists")

    def call_agent(self, text, resume, timeout, name, end_after_test=False):
        self.state["calls"] += 1
        self.save()
        self.test_ended_at = None
        if self.warning and not self.warning.get("sent") and time.time() >= self.warning["at"]:
            self.warning["sent"] = True
            text = self.warning_text(self.warning["deadline"] - time.time(), False) + "\n\n" + text
        command = ["prime-agent", "--offline", "--provider", "gateway", "--model", MODEL, "--cwd", lib.WORK]
        if resume:
            command.append("--continue")
        command += ["-p", text]
        path = os.path.join(AGENT_LOGS, f"{self.state['calls']:05d}_{name}.log")
        started = time.time()
        with open(path, "ab") as out:
            process = subprocess.Popen(command, cwd=lib.WORK, stdout=out, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            while process.poll() is None:
                time.sleep(1)
                self.tick()
                self.check_stop()
                warning = self.warning
                if warning and not warning.get("sent") and time.time() >= warning["at"] \
                        and time.time() - started < timeout - 30:
                    warning["sent"] = True
                    left = warning["deadline"] - time.time()
                    log(f"{name}: {span(left)} left in {warning['step']}; warning the agent")
                    stop_process(process)
                    command = command[:command.index("-p")] + ["-p", self.warning_text(left, True)]
                    if "--continue" not in command:
                        command.insert(command.index("-p"), "--continue")
                    with open(path, "ab") as out:
                        process = subprocess.Popen(command, cwd=lib.WORK, stdout=out, stderr=subprocess.STDOUT,
                                                   stdin=subprocess.DEVNULL, start_new_session=True)
                    continue
                if time.time() - started >= timeout:
                    log(f"{name}: the agent used its {int(timeout)}s; ending the call")
                    break
                if end_after_test and self.test_ended_at is not None \
                        and time.time() - self.test_ended_at >= ROUND_GRACE:
                    log(f"{name}: a short test ended {ROUND_GRACE}s ago; ending the session, the next one "
                        "starts fresh from the investigation")
                    break
        finally:
            stop_process(process)
        elapsed = time.time() - started
        self.quick = self.quick + 1 if elapsed < QUICK_SECONDS else 0
        if self.quick >= QUICK_EXITS_STOP:
            raise Stop(f"{self.quick} agent calls in a row ended within {QUICK_SECONDS}s", status=1)

    def run_agent(self, step, text, kinds, attempts=ATTEMPTS):
        self.context["accepts"] = kinds
        self.context["step"] = step
        lib.write_json(lib.CONTEXT, self.context)
        for kind in kinds:
            for directory in (lib.DRAFTS, lib.STAGED):
                path = os.path.join(directory, f"{kind}.json")
                if os.path.exists(path):
                    os.remove(path)
        deadline = time.time() + STEP_SECONDS[step]
        self.warning = {"at": deadline - WARN_SECONDS[step], "deadline": deadline, "step": step, "kinds": kinds}
        text = text.replace("[[BUDGET]]", span(STEP_SECONDS[step])).replace("[[WARNING]]",
                                                                             span(WARN_SECONDS[step]))
        errors = []
        staged = {}
        rounds = step in ISSUE_STEPS
        for attempt in range(ROUNDS if rounds else attempts):
            remaining = deadline - time.time()
            if remaining < 30:
                break
            if rounds:
                message = text if attempt == 0 else text + "\n\n" + self.round_note(attempt + 1, errors, deadline)
                self.call_agent(message, False, remaining, f"{step}_{attempt + 1}", end_after_test=True)
            else:
                message = text if attempt == 0 else RETRY.format(errors=bullet(errors))
                self.call_agent(message, attempt > 0, remaining, f"{step}_{attempt + 1}")
            staged, errors = self.collect(kinds)
            if not errors:
                return staged, True
        if step in WRAP_STEPS:
            staged, errors = self.wrap_up(step, kinds, errors)
            if not errors:
                return staged, True
        log(f"{step}: no accepted record after {attempts} attempt(s): {errors}")
        valid = {kind: draft for kind, draft in staged.items()
                 if draft is not None and not lib.VALIDATORS[kind](draft, self.context)}
        return valid, False

    def round_note(self, number, errors, deadline):
        start_sha = self.context["start_sha"]
        commits = [lib.git("log", "-1", "--format=%h %s", sha) for sha in lib.commits_between(start_sha)]
        tests = self.context.get("tests", [])
        return prompt("issue_round", ROUND=number, INVESTIGATION=lib.investigation_path(self.context),
                      START=start_sha[:10], COMMITS=bullet(commits),
                      DIRTY="the harness has uncommitted changes (`git status` in /work/harness shows them)"
                      if lib.dirty() else "the harness has no uncommitted changes",
                      TESTS=bullet(f"{tid}: {lib.test_result(tid)} (/work/tests/{tid}/test.json and checks.jsonl)"
                                   for tid in tests),
                      LEFT=lib.TESTS_PER_ISSUE - len(tests), MINUTES=max(0, int((deadline - time.time()) // 60)),
                      ERRORS=bullet(errors))

    def collect(self, kinds):
        staged = {kind: lib.read_json(os.path.join(lib.STAGED, f"{kind}.json")) for kind in kinds}
        errors = []
        for kind in kinds:
            if staged[kind] is None:
                errors.append(f"no accepted {kind} record: write it and hand it in with record.py {kind}")
            else:
                errors += [f"{kind}: {e}" for e in lib.VALIDATORS[kind](staged[kind], self.context)]
        return staged, errors

    def wrap_up(self, step, kinds, errors):
        if self.test is not None:
            self.end_test("this step's time is up")
        self.context["wrapping"] = True
        lib.write_json(lib.CONTEXT, self.context)
        issue_step = step in ("deepdive", "big_solve")
        log(f"{step}: time is up; the agent has {WRAP_SECONDS}s to wrap up")
        deadline = time.time() + WRAP_SECONDS
        self.warning = {"at": deadline - WARN_SECONDS["wrapup"], "deadline": deadline, "step": f"{step} wrap-up",
                        "kinds": kinds, "wrapup": True}
        try:
            self.call_agent(prompt("wrap_up_issue" if issue_step else "wrap_up", MINUTES=WRAP_SECONDS // 60,
                                   KINDS=", ".join(kinds), ERRORS=bullet(errors)),
                            True, WRAP_SECONDS, f"{step}_wrapup")
            return self.collect(kinds)
        finally:
            self.warning = None
            self.context.pop("wrapping", None)
            lib.write_json(lib.CONTEXT, self.context)

    def warning_text(self, left, interrupted):
        warning = self.warning
        note = ("\n\nYour session was interrupted to give you this message: anything that was under way when it "
                "arrived may not have finished, so check it and run it again if you still need it."
                if interrupted else "")
        if warning["step"] in ISSUE_STEPS:
            test = (f"A short test is running ({self.test['info']['tid']}); read its result as it comes in."
                    if self.test is not None else "No short test is running.")
            return prompt("warn_issue", LEFT=span(left), TEST=test, TESTS=len(self.context.get("tests", [])),
                          INVESTIGATION=lib.investigation_path(self.context), INTERRUPTED=note)
        return prompt("warn", LEFT=span(left), KINDS=", ".join(warning["kinds"]), INTERRUPTED=note)

    def tick(self):
        for name in sorted(os.listdir(lib.REQUESTS)):
            if not name.endswith(".json"):
                continue
            path = os.path.join(lib.REQUESTS, name)
            request = lib.read_json(path)
            os.remove(path)
            if not request:
                continue
            reply = self.start_test(request) if request.get("kind") == "start_test" else self.stop_test()
            lib.write_json(os.path.join(lib.REPLIES, f"{request['id']}.json"), reply)
        judge_now = time.time() - self.judged_at >= 10
        if judge_now:
            self.judged_at = time.time()
        if self.before is not None:
            info = self.before["info"]
            if self.before["process"].poll() is not None:
                error = lib.crash(os.path.join(RUN_LOGS, f"{info['tid']}.log"))
                self.end_before(f"the harness crashed ({error})" if error else "the run ended by itself", error)
            elif time.time() - info["started"] >= info["minutes"] * 60:
                self.end_before(f"the {info['minutes']}-minute limit")
            elif judge_now and lib.judge(info["tid"], info["criterion"])["met"]:
                self.end_before("the pass criterion was met")
        if self.test is not None:
            info = self.test["info"]
            if self.test_stop:
                self.end_test("a verdict ended it")
            elif judge_now and lib.judge(info["tid"], info["criterion"])["met"]:
                self.end_test("the pass criterion was met")
            elif self.test["process"].poll() is not None:
                error = lib.crash(os.path.join(RUN_LOGS, f"{info['tid']}.log"))
                if error:
                    self.end_test(f"the harness crashed ({error}); see /work/logs/{info['tid']}.log", crashed=error)
                else:
                    self.end_test("the run ended by itself; see its log")
            elif time.time() - info["started"] >= info["minutes"] * 60:
                self.end_test(f"the {info['minutes']}-minute limit")

    def stop_test(self):
        self.test_stop = True
        return {"ok": True}

    def start_test(self, request):
        issue = self.context.get("issue")
        if self.context.get("step") not in ("deepdive", "big_solve") or issue is None:
            return {"ok": False, "error": "short tests can only be run while you are working on an issue"}
        tests = self.context.setdefault("tests", [])
        if self.context.get("wrapping"):
            return {"ok": False, "error": "this step's time is up: no more short tests; wrap up"}
        if self.test is not None:
            return {"ok": False, "error": f"short test {self.test['info']['tid']} is still running"}
        if len(tests) >= lib.TESTS_PER_ISSUE:
            return {"ok": False, "error": f"this issue has used its {lib.TESTS_PER_ISSUE} short tests"}
        if lib.dirty():
            return {"ok": False, "error": "the harness has uncommitted changes; commit the fix before testing it"}
        names = lib.lint()
        if names:
            return {"ok": False, "error": lib.lint_error(names)}
        for part in ("test", "stop"):
            if len(str(request.get(part) or "").strip()) < 20:
                return {"ok": False, "error": f"--{part} must say concretely what to look for"}
        try:
            minutes = float(request.get("minutes") or lib.SHORT_TEST_MINUTES)
        except (TypeError, ValueError):
            return {"ok": False, "error": "--minutes must be a number"}
        if not 0 < minutes <= lib.SHORT_TEST_MINUTES:
            return {"ok": False, "error": f"a short test runs at most {lib.SHORT_TEST_MINUTES} minutes"}
        criterion = {key: value for key, value in (request.get("criterion") or {}).items() if value is not None}
        problem = lib.criterion_error(criterion)
        if problem:
            return {"ok": False, "error": problem}
        start = request.get("start")
        if start == lib.BEGINNING:
            game = request.get("game")
            if game not in GAMES:
                return {"ok": False, "error": f"--from {lib.BEGINNING} needs --game, one of {GAMES}"}
        else:
            checkpoint, problem = self.usable_checkpoint(start)
            if problem:
                return {"ok": False, "error": problem}
            game = checkpoint["game"]
        tid = f"t{self.state['cycle']:03d}_{issue['id'].lower()}_{chr(97 + len(tests))}_{short(game)}"
        while os.path.exists(os.path.join(lib.TESTS, tid)):
            tid = tid.replace(f"_{short(game)}", f"x_{short(game)}")
        directory = os.path.join(lib.TESTS, tid)
        os.makedirs(directory)
        info = {"tid": tid, "cycle": self.state["cycle"], "pid": self.pid, "issue": issue["id"], "game": game,
                "from": start, "test": request["test"], "stop": request["stop"], "minutes": minutes,
                "criterion": criterion, "started": time.time(), "commit": lib.head(), "status": "running"}
        info["baseline"], said = self.start_before(info)
        lib.write_json(os.path.join(directory, "test.json"), info)
        process, info["command"] = launch(tid, game, start, directory)
        lib.write_json(os.path.join(directory, "test.json"), info)
        self.test = {"info": info, "process": process, "directory": directory}
        self.test_stop = False
        tests.append(tid)
        lib.write_json(lib.CONTEXT, self.context)
        log(f"short test {tid} started from {start} for issue {issue['id']}: passes on "
            f"{lib.criterion_text(criterion)}; baseline {info['baseline']}")
        return {"ok": True, "tid": tid, "commit": info["commit"], "minutes": minutes,
                "criterion": lib.criterion_text(criterion), "baseline": said}

    def start_before(self, info):
        key = json.dumps([info["game"], info["from"], info["criterion"], info["minutes"]], sort_keys=True)
        known = self.context.setdefault("baselines", {})
        if key in known:
            return known[key], (f"The harness as it was before your fix was already run from this start with this "
                                f"criterion ({known[key]}); the test passes only if that run did not meet it.")
        if self.before is not None:
            self.end_before("another baseline was needed")
        tid = f"{info['tid']}_before"
        directory = os.path.join(lib.TESTS, tid)
        os.makedirs(directory)
        sha = self.context["start_sha"]
        before = {"tid": tid, "kind": "baseline", "cycle": info["cycle"], "pid": info["pid"], "issue": info["issue"],
                  "game": info["game"], "from": info["from"], "minutes": info["minutes"],
                  "criterion": info["criterion"], "started": time.time(), "commit": sha, "status": "running"}
        process, before["command"] = launch(tid, info["game"], info["from"], directory, cwd=baseline_tree(sha))
        lib.write_json(os.path.join(directory, "test.json"), before)
        self.before = {"info": before, "process": process, "directory": directory}
        known[key] = tid
        return tid, (f"The harness as it was before your fix ({sha[:10]}) is running from the same start at the same "
                     f"time ({tid}); the test passes only if that run does not meet the criterion.")

    def end_before(self, reason, crashed=None):
        stop_process(self.before["process"])
        info = dict(self.before["info"], status="ended", end_reason=reason, ended=time.time(), crashed=crashed)
        info["server"] = lib.judge(info["tid"], info["criterion"])
        lib.write_json(os.path.join(self.before["directory"], "test.json"), info)
        log(f"baseline {info['tid']} ended: {reason}; criterion {'met' if info['server']['met'] else 'not met'}")
        self.before = None

    def end_test(self, reason, crashed=None):
        stop_process(self.test["process"])
        info = dict(self.test["info"], status="ended", end_reason=reason, ended=time.time(), crashed=crashed)
        info["server"] = lib.judge(info["tid"], info["criterion"])
        lib.write_json(os.path.join(self.test["directory"], "test.json"), info)
        log(f"short test {info['tid']} ended: {reason}; criterion {'met' if info['server']['met'] else 'not met'}")
        self.test_ended_at = time.time()
        self.test = None
        self.test_stop = False

    def usable_checkpoint(self, ref):
        checkpoint, problem = lib.find_checkpoint(ref)
        if problem:
            return None, problem
        saves = server("GET", "/saves").get("saves")
        if saves is not None and not any(s["game"] == checkpoint["game"] and s["name"] == checkpoint["server_save"]
                                         for s in saves):
            return None, f"the server no longer has the game state of checkpoint {ref}"
        return checkpoint, None

    def startable(self, game):
        rows = []
        for other in sorted(os.listdir(lib.PLAYS)):
            info = lib.read_json(os.path.join(lib.PLAYS, other, "playthrough.json")) or {}
            if info.get("game") != game or other == self.pid:
                continue
            final = info.get("final_checkpoint")
            if final and lib.find_checkpoint(final)[1] is None:
                rows.append(f"{final}: the end of playthrough {other} ({info.get('end_reason')}, after "
                            f"{info.get('minutes')} minutes)")
            for kept in lib.read_jsonl(os.path.join(lib.PLAYS, other, "save_states.jsonl")):
                if lib.find_checkpoint(kept["id"])[1] is None:
                    rows.append(f"{kept['id']}: {kept['context']} Useful for: {kept['useful_for']}")
        return rows

    def latest_checkpoint(self, game):
        for other in sorted(os.listdir(lib.PLAYS), reverse=True):
            info = lib.read_json(os.path.join(lib.PLAYS, other, "playthrough.json")) or {}
            if info.get("game") != game or other == self.pid:
                continue
            kept = [row["id"] for row in lib.read_jsonl(os.path.join(lib.PLAYS, other, "save_states.jsonl"))]
            refs = [info.get("final_checkpoint")] + sorted(kept, key=lambda ref: -int(ref.rpartition(":")[2]))
            for ref in refs:
                if ref and self.usable_checkpoint(ref)[1] is None:
                    return ref
        return None

    def expectations(self, game):
        for cycle in range(self.state["cycle"] - 1, 0, -1):
            iteration = lib.read_json(os.path.join(lib.ITERATIONS, f"{cycle:03d}.json"))
            if iteration:
                return [row["text"] for row in iteration.get("expectations", []) if row["game"] in (game, "both")]
        return []

    def previous_pid(self, game=None):
        earlier = []
        for other in sorted(os.listdir(lib.PLAYS)):
            info = lib.read_json(os.path.join(lib.PLAYS, other, "playthrough.json")) or {}
            if other != self.pid and (game is None or info.get("game") == game):
                earlier.append(other)
        return earlier[-1] if earlier else None

    def phase_start(self):
        game = self.game
        self.state["pid"] = f"p{self.state['cycle']:03d}_{short(game)}"
        self.save()
        commit_leftovers("at the start of a playthrough")
        log_lint(f"at the start of {self.pid}")
        latest = self.latest_checkpoint(game)
        self.set_context(pid=self.pid, game=game, latest=latest)
        note = ""
        if os.path.exists(LAUNCH_NOTE):
            with open(LAUNCH_NOTE) as f:
                note = f"A note from the launcher. Do what it says first:\n\n{f.read().strip()}\n\n"
            os.remove(LAUNCH_NOTE)
        staged, _ = self.run_agent("start", prompt(
            "start", PID=self.pid, GAME=game, CYCLE=self.state["cycle"], NOTE=note,
            CHECKPOINTS=bullet(self.startable(game)), LATEST=latest or lib.BEGINNING,
            LAST_ITERATION=os.path.join(lib.ITERATIONS, f"{self.state['cycle'] - 1:03d}.md")), ["start"])
        choice = staged.get("start") or {"from": lib.BEGINNING, "why": "No accepted choice; started from the beginning."}
        if choice["from"] != lib.BEGINNING and self.usable_checkpoint(choice["from"])[1]:
            log(f"start: {choice['from']} cannot be used; starting from the beginning")
            choice = {"from": lib.BEGINNING, "why": f"{choice['from']} could not be loaded; started from the beginning."}
        previous = self.previous_pid(game)
        earlier = (lib.read_json(os.path.join(lib.PLAYS, previous, "playthrough.json")) or {}) if previous else {}
        since = lib.git("log", "--oneline", f"{earlier['harness_commit']}..HEAD").splitlines() \
            if earlier.get("harness_commit") else []
        os.makedirs(self.play_dir(), exist_ok=True)
        process, command = launch(self.pid, game, choice["from"], self.play_dir())
        info = {"pid": self.pid, "cycle": self.state["cycle"], "game": game, "from": choice["from"],
                "why": choice["why"], "harness_commit": lib.head(),
                "harness_subject": lib.git("log", "-1", "--format=%s"),
                "commits_since_previous_playthrough_of_this_game": since, "model": MODEL, "command": command,
                "started": time.time(), "started_utc": lib.stamp(time.time())}
        lib.write_json(self.play_dir("playthrough.json"), info)
        self.play = process
        self.state.update(phase="long", played=0, segment_started=time.time(), check=0, missed=0,
                          last_check=time.time())
        self.save()
        log(f"playthrough {self.pid} started from {choice['from']} on harness {info['harness_commit'][:10]}")

    def played(self):
        return self.state["played"] + time.time() - self.state["segment_started"]

    def phase_long(self):
        if self.play is None:
            self.play, _ = launch(self.pid, self.game, None, self.play_dir())
            played = self.state["played"] + max(0.0, self.state["last_check"] - self.state["segment_started"])
            self.state.update(played=played, segment_started=time.time(), last_check=time.time())
            self.save()
            log(f"playthrough {self.pid} relaunched after a controller restart")
        reason = None
        while reason is None:
            time.sleep(2)
            self.check_stop()
            if self.game in lib.cleared_games() and any(
                    r.get("kind") == "cleared" for r in lib.progress_records(self.pid)):
                reason = "the game was cleared"
            elif self.play.poll() is not None:
                error = lib.crash(os.path.join(RUN_LOGS, f"{self.pid}.log"))
                reason = f"the harness crashed ({error})" if error else "the run ended by itself; see its log"
            elif self.played() >= lib.LONG_SECONDS:
                reason = f"the {lib.LONG_SECONDS // 60}-minute limit"
            elif time.time() - self.state["last_check"] >= lib.CHECK_SECONDS:
                verdict = self.do_check()
                if verdict == "stuck":
                    reason = "the check judged it stuck"
                elif self.state["missed"] >= MISSED_CHECKS_END:
                    reason = f"{self.state['missed']} checks in a row were not completed"
        stop_process(self.play)
        self.play = None
        points = lib.checkpoints(self.pid)
        info = lib.read_json(self.play_dir("playthrough.json"))
        info.update(ended=time.time(), ended_utc=lib.stamp(time.time()), end_reason=reason,
                    minutes=round(self.played() / 60, 1), checks=self.state["check"],
                    final_checkpoint=f"{self.pid}:{points[-1]['id']}" if points else None)
        lib.write_json(self.play_dir("playthrough.json"), info)
        self.state.update(phase="review")
        self.save()
        log(f"playthrough {self.pid} ended after {info['minutes']} minutes: {reason}")

    def phase_review(self):
        try:
            rows, overview = screen_review.Reviewer(self.pid).run()
            log(f"screen review of {self.pid}: {len(rows)} episode(s), "
                f"{sum(1 for r in rows if r['mismatch'])} disagree with the harness"
                + (f"; overview failed: {overview['error']}" if "error" in overview else ""))
        except Exception as error:
            lib.write_text(self.play_dir("screen_review.md"),
                           f"# Screen review of {self.pid}\n\nThe review failed: {type(error).__name__}: {error}\n")
            log(f"screen review of {self.pid} failed: {type(error).__name__}: {error}")
        self.state.update(phase="conclude")
        self.save()

    def do_check(self):
        now = time.time()
        since = self.state["last_check"]
        number = self.state["check"] + 1
        self.state.update(check=number, last_check=now)
        self.save()
        points = lib.checkpoints(self.pid)
        checkpoint = dict(points[-1], ref=f"{self.pid}:{points[-1]['id']}") if points else None
        measured = lib.signal(self.pid, since, now)
        digest_path = self.play_dir("digests", f"check_{number:03d}.md")
        try:
            lib.write_text(digest_path, lib.digest(self.pid, since, now, f"check_{number:03d}"))
        except Exception as error:
            lib.write_text(digest_path, f"The digest could not be built: {type(error).__name__}: {error}\n")
            log(f"check {number}: digest failed: {type(error).__name__}: {error}")
        expectations = self.expectations(self.game)
        self.set_context(pid=self.pid, game=self.game, check=number, recommendation=measured["recommendation"])
        staged, ok = self.run_agent("check", prompt(
            "check", PID=self.pid, GAME=self.game, NUMBER=number, MINUTES=round(self.played() / 60),
            DIGEST=digest_path, CHECKS=self.play_dir("checks.md"), SIGNAL=measured["text"],
            EXPECTATIONS=bullet(expectations)), ["check"], attempts=2)
        entry = {"check": number, "t": now, "utc": lib.stamp(now), "minutes": round(self.played() / 60, 1),
                 "checkpoint": checkpoint, "recommendation": measured["recommendation"],
                 "signal": {k: v for k, v in measured.items() if k != "text"}, "signal_text": measured["text"],
                 "digest": digest_path}
        if ok:
            entry.update(staged["check"])
            self.state["missed"] = 0
        else:
            entry["missed"] = True
            self.state["missed"] += 1
        said = entry.get("stuck", {}).get("verdict")
        verdict, why = self.decide(measured, said)
        entry.update(decided=verdict, decided_why=why)
        self.save()
        lib.append_jsonl(self.play_dir("checks.jsonl"), entry)
        self.render_checks()
        log(f"check {number} of {self.pid}: {'missed' if not ok else said}; controller recommended "
            f"{measured['recommendation']}; decided {verdict} ({why})")
        return verdict

    def decide(self, measured, said):
        recommended = measured["recommendation"]
        if recommended == "stuck":
            if said == "progressing" and not self.state.get("deferred"):
                self.state["deferred"] = True
                return "progressing", ("the server's counts say stuck; the check disagreed, which holds the "
                                       "playthrough open for one more check and no longer")
            return "stuck", f"the server's counts say stuck ({measured['why']})"
        self.state["deferred"] = False
        if recommended == "progressing":
            if said == "stuck" and not measured.get("hard_15"):
                return "stuck", ("the check judged it stuck, and the server counted no new map, story event, flag, "
                                 "badge or level in the last 15 minutes")
            return "progressing", f"the server's counts say progressing ({measured['why']})"
        return said, "the server has too little to go on, so the check's verdict stands"

    def render_checks(self):
        lines = [f"# Checks of {self.pid}", ""]
        for row in lib.read_jsonl(self.play_dir("checks.jsonl")):
            checkpoint = (row.get("checkpoint") or {}).get("ref")
            lines += [f"## Check {row['check']}: {row['utc']} UTC, minute {row['minutes']}", "",
                      f"Latest checkpoint: {checkpoint}", "", row["signal_text"], ""]
            if row.get("missed"):
                lines += ["The check was not completed."
                          + (f" Decided: {row['decided']}. {row['decided_why']}" if row.get("decided") else ""), ""]
                continue
            lines += [f"**Intentions.** {row['summary']['intentions']}", "",
                      f"**Plans.** {row['summary']['plans']}", "",
                      f"**Attempts.** {row['summary']['attempts']}", "",
                      f"**On screen.** {row['summary']['on_screen']}", ""]
            for issue in row["issues"]:
                lines += [f"- Issue `{issue['code']}` at `{issue['locus']}`: {issue['observation']} "
                          f"Cause: {issue['cause']} Correct behaviour: {issue['correct_behavior']}"]
            stuck = row["stuck"]
            lines += ["", f"**The check's verdict: {stuck['verdict']}.** {stuck['reasoning']}"
                      + (f" Disagreement with the controller: {stuck['disagreement']}"
                         if stuck.get("disagreement") else ""), ""]
            if row.get("decided"):
                lines += [f"**Decided: {row['decided']}.** {row['decided_why']}", ""]
        lib.write_text(self.play_dir("checks.md"), "\n".join(lines) + "\n")

    def render_issues(self, name, title):
        rows = lib.read_jsonl(self.play_dir(f"{name}.jsonl"))
        lines = [f"# {title} of {self.pid}", ""]
        for row in rows:
            fix = row.get("fix")
            lines += [f"## {row['id']} (rank {row['rank']})"
                      + (f": `{row['code']}` at `{row['locus']}`" if "code" in row else ""), "",
                      row["description"], "", f"- Where: {row['where']}",
                      f"- Probable cause: {row['probable_cause']}",
                      f"- Present in previous: {row['present_in_previous']}"]
            if "likely_gain" in row:
                lines.append(f"- Likely gain: {row['likely_gain']}; solvability: {row['solvability']}")
            if row.get("screen_review"):
                lines.append(f"- Screen review: {row['screen_review']}")
            if "proposed_change" in row:
                lines.append(f"- Proposed change: {row['proposed_change']}")
            if fix is None:
                lines.append("- Fix: (not addressed)" if row.get("skipped") else "- Fix:")
            else:
                lines.append(f"- Fix: {fix['status']}; commits {[c[:10] for c in fix['commits']] or 'none'}; "
                             f"short tests {fix['tests'] or 'none'}. {fix.get('note') or fix.get('diagnosis')}")
            lines.append("")
        lib.write_text(self.play_dir(f"{name}.md"), "\n".join(lines) + "\n")

    def phase_conclude(self):
        expectations = self.expectations(self.game)
        previous = self.previous_pid()
        reviewed = lib.read_jsonl(self.play_dir("screen_review.jsonl"))
        self.set_context(pid=self.pid, game=self.game, expectations=expectations, screen_review=bool(reviewed),
                         mismatches=[r["episode"] for r in reviewed if r.get("mismatch")])
        played = lib.read_json(self.play_dir("playthrough.json")) or {}
        small, big = lib.quota(played.get("minutes") or 0, str(played.get("end_reason")).startswith("the harness crashed"))
        self.state["quota"] = {"issues": small, "big": big}
        self.save()
        log(f"{self.pid} played {played.get('minutes')} minutes ({played.get('end_reason')}): {small} issue(s) and "
            f"{big} larger issue(s) will be worked on")
        staged, _ = self.run_agent("conclude", prompt(
            "conclude", PID=self.pid, GAME=self.game, DIR=self.play_dir(),
            LOG=os.path.join(RUN_LOGS, f"{self.pid}.log"), LIMIT=lib.keep_limit(self.pid),
            CANDIDATES=bullet(lib.candidates(self.pid)), EXPECTATIONS=bullet(expectations),
            PREVIOUS=os.path.join(lib.PLAYS, previous, "issues.md") if previous else "(there is none yet)",
            TOP=small, MINUTES=played.get("minutes")), ["saves", "issues", "summary"])
        points = {f"{self.pid}:{row['id']}": row for row in lib.checkpoints(self.pid)}
        lib.write_jsonl(self.play_dir("save_states.jsonl"),
                        [dict(row, server_save=points[row["id"]]["server_save"])
                         for row in (staged.get("saves") or {"keep": []})["keep"]])
        issues = sorted((staged.get("issues") or {"issues": []})["issues"], key=lambda row: row["rank"])
        for row in issues:
            row["fix"] = None
            row["skipped"] = row["rank"] > small
        lib.write_jsonl(self.play_dir("issues.jsonl"), issues)
        lib.settle_fixes(self.pid, self.game, played.get("minutes") or 0, issues)
        self.render_issues("issues", "Issues")
        summary = staged.get("summary") or {"summary": "The conclusion step did not produce a summary.",
                                            "expectations": []}
        lines = [f"# Playthrough {self.pid}", "", summary["summary"], ""]
        if summary.get("screen_review"):
            lines += [f"**Against the screen review** ({self.play_dir('screen_review.md')}): "
                      f"{summary['screen_review']}", ""]
        for text, row in zip(expectations, summary["expectations"]):
            lines.append(f"- Expected: {text} Held: {row['held']}. {row['evidence']}")
        lib.write_text(self.play_dir("summary.md"), "\n".join(lines) + "\n")
        self.state.update(phase="deepdive")
        self.save()
        log(f"conclusion of {self.pid}: {len(issues)} issue(s), "
            f"{len((staged.get('saves') or {'keep': []})['keep'])} checkpoint(s) kept")

    def solve(self, name, step, row):
        commit_leftovers("before an issue step")
        start_sha = lib.head()
        self.set_context(pid=self.pid, game=self.game, issue=row, start_sha=start_sha, tests=[])
        previous = row.get("present_in_previous", "no")
        earlier = ""
        if previous != "no":
            other, _, issue_id = previous.partition(":")
            earlier = prompt("earlier_fix", PREVIOUS=previous,
                             INVESTIGATION=os.path.join(lib.PLAYS, other, "investigations", f"{issue_id}.md"),
                             ISSUES=os.path.join(lib.PLAYS, other, "issues.md"))
        staged, ok = self.run_agent(step, prompt(
            step, PID=self.pid, GAME=self.game, DIR=self.play_dir(), ISSUE=json.dumps(row, indent=1),
            ISSUE_ID=row["id"], INVESTIGATION=lib.investigation_path(self.context), EARLIER=earlier,
            START=start_sha[:10], TESTS=lib.TESTS_PER_ISSUE, MINUTES=lib.SHORT_TEST_MINUTES, GRACE=ROUND_GRACE // 60,
            CHECKPOINTS=bullet(f"{self.pid}:{p['id']} (episode {p['episode']}, step {p['steps']}, "
                               f"{lib.stamp(p['t'])} UTC)" for p in lib.checkpoints(self.pid)[-60:])),
            ["confirm", "fix"] if step == "deepdive" else ["fix"])
        if self.test is not None:
            self.end_test("the issue step ended")
        if self.before is not None:
            self.end_before("the issue step ended")
        drop_baseline_tree()
        ran = self.context.get("tests", [])
        tests = [f"{tid}: {lib.test_result(tid)}" for tid in ran]
        if ok:
            draft = staged["fix"]
            fix = {"status": draft["status"], "commits": lib.commits_between(start_sha)
                   if draft["status"] in ("fixed", "unverified") else [], "tests": tests, "diagnosis": draft["diagnosis"],
                   "note": draft.get("note"), "investigation": lib.investigation_path(self.context),
                   "confirmation": staged.get("confirm")}
        else:
            restore_harness(start_sha)
            fix = {"status": "deferred", "commits": [], "tests": tests, "diagnosis": None,
                   "note": "The step ended without an accepted record, so the harness was put back as it was.",
                   "investigation": lib.investigation_path(self.context)}
        rows = lib.read_jsonl(self.play_dir(f"{name}.jsonl"))
        for other in rows:
            if other["id"] == row["id"]:
                other["fix"] = fix
        lib.write_jsonl(self.play_dir(f"{name}.jsonl"), rows)
        self.render_issues(name, "Issues" if name == "issues" else "Larger issues")
        if fix["status"] in ("fixed", "unverified"):
            key = f"{self.pid}:{row['id']}"
            lib.append_jsonl(lib.FIXES, {"key": key, "pid": self.pid, "cycle": self.state["cycle"], "game": self.game,
                                         "status": "tested" if fix["status"] == "fixed" else "unverified",
                                         "how": fix["status"], "commits": fix["commits"], "t": time.time()})
            lib.render_fixes()
            passed = lib.read_json(os.path.join(lib.TESTS, ran[-1], "test.json")) if ran else None
            if fix["status"] == "fixed" and passed:
                cases = [case for case in lib.read_jsonl(lib.CASES) if case["id"] != key]
                cases.append({"id": key, "game": passed["game"], "from": passed["from"],
                              "criterion": passed["criterion"], "minutes": passed["minutes"],
                              "what": passed["test"], "cycle": self.state["cycle"], "fails": 0, "last_run": 0})
                lib.write_jsonl(lib.CASES, cases[-lib.REGRESSION_MAX:])
        log(f"{row['id']} of {self.pid}: {fix['status']}, commits {[c[:10] for c in fix['commits']]}, tests {tests}")
        log_lint(f"after {row['id']} of {self.pid}")

    def solve_all(self, name, step, limit):
        while True:
            rows = [row for row in lib.read_jsonl(self.play_dir(f"{name}.jsonl"))
                    if row.get("fix") is None and row["rank"] <= limit]
            if not rows:
                return
            self.solve(name, step, rows[0])

    def quota(self, kind, default):
        return (self.state.get("quota") or {}).get(kind, default)

    def phase_deepdive(self):
        self.solve_all("issues", "deepdive", self.quota("issues", lib.ISSUES_PER_CYCLE))
        self.state.update(phase="big_identify")
        self.save()

    def issue_history(self):
        rows = []
        for other in sorted(os.listdir(lib.PLAYS)):
            if other == self.pid:
                continue
            for kind in ("big_issues", "issues"):
                for row in lib.read_jsonl(os.path.join(lib.PLAYS, other, f"{kind}.jsonl")):
                    earlier = row.get("present_in_previous") or "no"
                    if kind == "issues" and earlier == "no":
                        continue
                    fix = row.get("fix") or {}
                    status = fix.get("status") or "not worked on"
                    repeats = f", repeats {earlier}" if earlier != "no" else ""
                    text = " ".join(str(row.get("description", "")).split())
                    text = text if len(text) <= 240 else text[:240] + "..."
                    rows.append(f"{other}:{row['id']} ({status}{repeats}): {text}")
        return bullet(rows)

    def battery_text(self):
        path = os.path.join(lib.BATTERY, "battery.md")
        if not os.path.exists(path):
            return "(no battery has been run yet)"
        with open(path) as f:
            return f"{path}:\n\n{f.read().strip()}"

    def phase_big_identify(self):
        most = self.quota("big", lib.BIG_ISSUES_PER_CYCLE)
        self.set_context(pid=self.pid, game=self.game, max_big=most)
        previous = self.previous_pid()
        staged = {}
        if most:
            staged, _ = self.run_agent("big_identify", prompt(
                "big_identify", PID=self.pid, GAME=self.game, DIR=self.play_dir(), MAX=most,
                PREVIOUS=os.path.join(lib.PLAYS, previous) if previous else "(there is none yet)",
                HISTORY=self.issue_history(), LEDGER=lib.fixes_summary(), BATTERY=self.battery_text(),
                METRICS=lib.render_metrics()), ["big_issues"])
        else:
            log(f"{self.pid} was too short to show a larger issue; the step is skipped")
        issues = sorted((staged.get("big_issues") or {"issues": []})["issues"], key=lambda row: row["rank"])
        for row in issues:
            row["fix"] = None
        lib.write_jsonl(self.play_dir("big_issues.jsonl"), issues)
        self.render_issues("big_issues", "Larger issues")
        self.state.update(phase="big_solve")
        self.save()
        log(f"larger issues of {self.pid}: {len(issues)}")

    def phase_big_solve(self):
        self.solve_all("big_issues", "big_solve", self.quota("big", lib.BIG_ISSUES_PER_CYCLE))
        self.state.update(phase="regress")
        self.save()

    def side_runs(self, runs):
        results = []
        waiting = list(runs)
        going = []
        while waiting or going:
            while waiting and len(going) < lib.SIDE_RUNS:
                run = waiting.pop(0)
                directory = os.path.join(lib.TESTS, run["tid"])
                os.makedirs(directory, exist_ok=True)
                info = dict(run, cycle=self.state["cycle"], started=time.time(), commit=lib.head(), status="running")
                process, info["command"] = launch(run["tid"], run["game"], run.get("from"), directory,
                                                  scene=run.get("scene"))
                lib.write_json(os.path.join(directory, "test.json"), info)
                going.append((info, process, directory))
            time.sleep(5)
            self.check_stop()
            for item in list(going):
                info, process, directory = item
                reason = crashed = None
                if process.poll() is not None:
                    crashed = lib.crash(os.path.join(RUN_LOGS, f"{info['tid']}.log"))
                    reason = f"the harness crashed ({crashed})" if crashed else "the run ended by itself"
                elif time.time() - info["started"] >= info["minutes"] * 60:
                    reason = f"the {info['minutes']}-minute limit"
                elif info.get("criterion") and lib.judge(info["tid"], info["criterion"])["met"]:
                    reason = "the pass criterion was met"
                if reason is None:
                    continue
                stop_process(process)
                going.remove(item)
                info.update(status="ended", end_reason=reason, ended=time.time(), crashed=crashed,
                            measured=lib.measure(info["tid"]))
                if info.get("criterion"):
                    info["server"] = lib.judge(info["tid"], info["criterion"])
                lib.write_json(os.path.join(directory, "test.json"), info)
                log(f"{info['kind']} run {info['tid']} ended: {reason}")
                results.append(info)
        return results

    def phase_regress(self):
        cycle = self.state["cycle"]
        cases = lib.read_jsonl(lib.CASES)
        usable = [case for case in cases if case["cycle"] < cycle and not case.get("retired")
                  and (case["from"] == lib.BEGINNING or self.usable_checkpoint(case["from"])[1] is None)]
        picked = sorted(usable, key=lambda case: (case.get("last_run", 0), case["cycle"]))[:lib.REGRESSION_CASES]
        lines = [f"# Regression cases run on the harness after cycle {cycle}", ""]
        if picked and lib.lint():
            lines.append("Not run: the harness has undefined names.")
            picked = []
        runs = [{"tid": f"r{cycle:03d}_{n + 1}_{short(case['game'])}", "kind": "regression", "case": case["id"],
                 "game": case["game"], "from": case["from"], "criterion": case["criterion"],
                 "minutes": case["minutes"]} for n, case in enumerate(picked)]
        results = {info["case"]: info for info in self.side_runs(runs)} if runs else {}
        ledger = lib.read_jsonl(lib.FIXES)
        failed = []
        for case in cases:
            info = results.get(case["id"])
            if info is None:
                continue
            met = bool(info["server"]["met"])
            case.update(last_run=cycle, fails=0 if met else case.get("fails", 0) + 1)
            lines.append(f"- {case['id']} ({info['tid']}, from {case['from']}): "
                         f"{'passed' if met else 'FAILED'}: {lib.criterion_text(case['criterion'])}; measured "
                         f"{info['measured']}. It tests: {case['what']}")
            if not met:
                failed.append(case["id"])
            if case["fails"] >= 2:
                case["retired"] = cycle
                for row in ledger:
                    if row["key"] == case["id"] and row["status"] in ("tested", "held"):
                        row.update(status="regressed", regressed_in=cycle)
        if not runs and len(lines) == 2:
            lines.append("No case from an earlier cycle can be run yet.")
        lib.write_jsonl(lib.CASES, cases)
        lib.write_jsonl(lib.FIXES, ledger)
        lib.render_fixes()
        lib.write_text(self.play_dir("regressions.md"), "\n".join(lines) + "\n")
        log(f"regression cases after cycle {cycle}: {len(runs)} run, failed {failed}")
        self.state.update(phase="iteration")
        self.save()

    def phase_battery(self):
        cycle = self.state["cycle"]
        runs = []
        if not lib.lint():
            runs = [{"tid": f"c{cycle:03d}_{short(game)}", "kind": "cold", "game": game, "from": lib.BEGINNING,
                     "minutes": lib.COLD_MINUTES} for game in GAMES]
            scenes = sorted((game, name) for game, names in (server("GET", "/scenes").get("scenes") or {}).items()
                            for name in names)
            first = (cycle // max(1, lib.BATTERY_EVERY)) * lib.SCENES_PER_BATTERY
            for n in range(min(lib.SCENES_PER_BATTERY, len(scenes))):
                game, name = scenes[(first + n) % len(scenes)]
                runs.append({"tid": f"s{cycle:03d}_{n + 1}_{short(game)}", "kind": "scene", "game": game,
                             "scene": name, "minutes": lib.SCENE_MINUTES})
        runs = [run for run in runs if not os.path.exists(os.path.join(lib.TESTS, run["tid"]))]
        rows = []
        for info in self.side_runs(runs):
            measured = info["measured"] or {}
            row = {"tid": info["tid"], "kind": info["kind"], "game": info["game"], "scene": info.get("scene"),
                   "minutes": info["minutes"], "crashed": info["crashed"],
                   **{key: measured.get(key) for key in ("steps", "new_tiles", "maps_reached", "events", "new_flags",
                                                         "badges_held", "at")}}
            if info["kind"] == "scene":
                row["alive"] = not info["crashed"] and (measured.get("steps") or 0) >= lib.SCENE_ALIVE_STEPS
                row["moved"] = row["alive"] and ((measured.get("new_tiles") or 0) >= lib.SCENE_MOVED_TILES
                                                 or bool(measured.get("new_maps") or measured.get("new_events")
                                                         or measured.get("new_flags")))
            rows.append(row)
        if rows:
            lib.write_json(os.path.join(lib.BATTERY, f"{cycle:03d}.json"),
                           {"cycle": cycle, "commit": lib.head(), "t": time.time(), "rows": rows})
            self.render_battery()
        log(f"battery before cycle {cycle}: {len(rows)} run(s)")
        self.state.update(phase="start")
        self.save()

    def render_battery(self):
        lines = ["# Battery: the harness from a cold start, scored by the server", "",
                 "Every few cycles the controller runs the current harness with empty memory: from the beginning of "
                 f"each game for {lib.COLD_MINUTES:g} minutes, and from places it has never started in (\"scenes\") "
                 f"for {lib.SCENE_MINUTES:g} minutes each. A scene is `alive` when the harness took at least "
                 f"{lib.SCENE_ALIVE_STEPS} accepted steps without crashing, and `moved` when it also stood on "
                 f"{lib.SCENE_MOVED_TILES} new grid spots or reached a new map, story event or flag. The runs are "
                 "under /work/tests/<run>; digest.py reads them.", ""]
        best = {}
        for name in sorted(os.listdir(lib.BATTERY)):
            battery = lib.read_json(os.path.join(lib.BATTERY, name)) if name.endswith(".json") else None
            if not battery:
                continue
            lines += [f"## Before cycle {battery['cycle']} (harness {battery['commit'][:10]})", ""]
            for row in battery["rows"]:
                if row["kind"] == "cold":
                    reached = (row["maps_reached"] or 0, row["events"] or 0)
                    worse = row["game"] in best and reached < best[row["game"]][0]
                    lines.append(f"- cold start, {row['game']} ({row['tid']}): {row['maps_reached']} maps, "
                                 f"{row['events']} story events, {row['badges_held']} badge(s), {row['steps']} steps"
                                 + (f"; CRASHED: {row['crashed']}" if row["crashed"] else "")
                                 + (f"; WORSE than before cycle {best[row['game']][1]} ({best[row['game']][0][0]} "
                                    f"maps, {best[row['game']][0][1]} events)" if worse else ""))
                    if row["game"] not in best or reached > best[row["game"]][0]:
                        best[row["game"]] = (reached, battery["cycle"])
            scenes = [row for row in battery["rows"] if row["kind"] == "scene"]
            if scenes:
                lines.append(f"- scenes: {sum(1 for r in scenes if r['alive'])} of {len(scenes)} alive, "
                             f"{sum(1 for r in scenes if r['moved'])} moved")
                lines += [f"  - {row['game']} {row['scene']} ({row['tid']}): {row['steps']} steps, "
                          f"{row['new_tiles']} new grid spots"
                          + (f"; CRASHED: {row['crashed']}" if row["crashed"] else
                             "" if row["moved"] else "; DID NOT MOVE" if row["alive"] else "; NOT ALIVE")
                          for row in scenes]
            lines.append("")
        lib.write_text(os.path.join(lib.BATTERY, "battery.md"), "\n".join(lines) + "\n")

    def phase_iteration(self):
        rows = lib.read_jsonl(self.play_dir("issues.jsonl")) + lib.read_jsonl(self.play_dir("big_issues.jsonl"))
        fixed = [{"issue": row["id"], "commits": row["fix"]["commits"], "status": row["fix"]["status"]}
                 for row in rows if row.get("fix") and row["fix"]["status"] in ("fixed", "unverified")]
        deferred = [row["id"] for row in rows if row.get("fix") and row["fix"]["status"] == "deferred"]
        unconfirmed = [row for row in rows if row.get("fix") and row["fix"]["status"] == "not_confirmed"]
        self.set_context(pid=self.pid, game=self.game, fixed=fixed, deferred=deferred, games=GAMES)
        cycle = self.state["cycle"]
        metrics = self.cycle_metrics(len(fixed))
        regressions = self.play_dir("regressions.md")
        staged, ok = self.run_agent("iteration", prompt(
            "iteration", PID=self.pid, GAME=self.game, DIR=self.play_dir(), CYCLE=cycle,
            NEXT_GAME=GAMES[cycle % len(GAMES)], FIXED=bullet(f"{r['issue']} ({r['status']}): {[c[:10] for c in r['commits']]}"
                                                              for r in fixed),
            DEFERRED=bullet(deferred), TESTS=lib.TESTS, REGRESSIONS=regressions, LEDGER=lib.fixes_summary(),
            METRICS=metrics,
            UNCONFIRMED=bullet(f"{r['id']}: {r['fix']['note']}" for r in unconfirmed)), ["iteration"])
        draft = staged.get("iteration") or {
            "summary": "The iteration step did not produce a summary.", "expectations": [],
            "changes": [{"commit": c, "issue": r["issue"], "what": ""} for r in fixed for c in r["commits"]],
            "deferred": [{"issue": issue, "why": ""} for issue in deferred]}
        lib.write_json(os.path.join(lib.ITERATIONS, f"{cycle:03d}.json"), dict(draft, pid=self.pid, cycle=cycle))
        lines = [f"# Iteration {cycle} (after playthrough {self.pid})", "", draft["summary"], "", "## Changes", ""]
        lines += [f"- `{str(row.get('commit'))[:10]}` ({row.get('issue')}): {row.get('what')}"
                  for row in draft["changes"]] or ["- none"]
        lines += ["", "## Deferred", ""]
        lines += [f"- {row.get('issue')}: {row.get('why')}" for row in draft["deferred"]] or ["- none"]
        lines += ["", "## Not confirmed in the records", ""]
        lines += [f"- {row['id']}: {row['fix']['note']}" for row in unconfirmed] or ["- none"]
        lines += ["", "## What the next playthroughs should show", ""]
        lines += [f"- ({row['game']}) {row['text']}" for row in draft["expectations"]] or ["- none"]
        lines += ["", "## Progress and cost", "", metrics, "", "## Fixes so far", "", lib.fixes_summary()]
        if os.path.exists(regressions):
            with open(regressions) as f:
                lines += ["", f.read().strip().replace("# Regression", "## Regression", 1)]
        lib.write_text(os.path.join(lib.ITERATIONS, f"{cycle:03d}.md"), "\n".join(lines) + "\n")
        self.delete_checkpoints()
        log(f"iteration {cycle} written; {len(fixed)} fixed, {len(deferred)} deferred, "
            f"{len(unconfirmed)} not confirmed")
        self.state.update(cycle=cycle + 1, phase=self.phase_after_iteration(cycle + 1), pid=None, quota=None)
        self.save()

    def phase_after_iteration(self, cycle):
        return "battery" if lib.BATTERY_EVERY > 0 and (cycle - 1) % lib.BATTERY_EVERY == 0 else "start"

    def cycle_metrics(self, fixes):
        cycle = self.state["cycle"]
        rows = [row for row in lib.read_jsonl(lib.METRICS) if row["cycle"] != cycle]
        info = lib.read_json(self.play_dir("playthrough.json")) or {}
        measured = lib.measure(self.pid, info.get("started", 0), info.get("ended")) or {}
        total = spent()
        before = [row["spent"] for row in rows if row.get("spent") is not None]
        gain = (measured.get("new_maps") or 0) + (measured.get("new_events") or 0) + (measured.get("badges") or 0)
        rows.append({"cycle": cycle, "pid": self.pid, "game": self.game, "minutes": info.get("minutes"),
                     "steps": measured.get("steps"), "new_maps": measured.get("new_maps"),
                     "new_events": measured.get("new_events"), "badges": measured.get("badges"), "gain": gain,
                     "spent": total, "cost": None if total is None else round(total - (before[-1] if before else 0), 2),
                     "fixes": fixes, "harness_lines": lib.harness_lines()})
        lib.write_jsonl(lib.METRICS, rows)
        return lib.render_metrics()

    def delete_checkpoints(self):
        info = lib.read_json(self.play_dir("playthrough.json")) or {}
        keep = {row["id"] for row in lib.read_jsonl(self.play_dir("save_states.jsonl"))}
        if info.get("final_checkpoint"):
            keep.add(info["final_checkpoint"])
        keep |= {case["from"] for case in lib.read_jsonl(lib.CASES) if not case.get("retired")}
        runs = [(self.pid, self.game)]
        for tid in sorted(os.listdir(lib.TESTS)):
            test = lib.read_json(os.path.join(lib.TESTS, tid, "test.json")) or {}
            if test.get("cycle") == self.state["cycle"]:
                runs.append((tid, test["game"]))
        points = [(run, game, row) for run, game in runs for row in lib.checkpoints(run)]
        kept_memory = {path for run, _, row in points if f"{run}:{row['id']}" in keep for path in row["memory"]}
        gone = lib.deleted_saves()
        removed = 0
        for run, game, row in points:
            if f"{run}:{row['id']}" in keep or row["server_save"] in gone:
                continue
            server("DELETE", f"/saves/{game}/{row['server_save']}")
            lib.append_jsonl(lib.DELETED, {"t": time.time(), "run": run, "id": row["id"],
                                           "server_save": row["server_save"]})
            gone.add(row["server_save"])
            removed += 1
            for path in row["memory"]:
                if path not in kept_memory and os.path.exists(path):
                    os.remove(path)
        log(f"checkpoints of {self.pid} and its short tests: kept {sorted(keep)}, deleted {removed}")

    def loop(self):
        while True:
            self.check_stop()
            if GAMES and all(game in lib.cleared_games() for game in GAMES):
                raise Stop(f"every game is cleared: {GAMES}")
            getattr(self, f"phase_{self.state['phase']}")()


def main():
    controller = Controller()
    lib.lint()
    log(f"controller started at cycle {controller.state['cycle']}, phase {controller.state['phase']}")
    try:
        controller.loop()
    except Stop as stop:
        log(f"stopping: {stop}")
        status = stop.status
    finally:
        stop_process(controller.play)
        if controller.test is not None:
            stop_process(controller.test["process"])
    sys.exit(status)


if __name__ == "__main__":
    main()
