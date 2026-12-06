import os
import subprocess
import sys
import time

os.environ["TRAIN_MODE"] = "deploy"

import cycle
import cyclelib as lib
from cycle import Stop, commit_leftovers, log, log_lint, restore_harness, short, stop_process

cycle.PROMPTS = os.path.join(lib.HERE, "prompts_deploy")
cycle.ISSUE_STEPS = ()

NAME = os.environ.get("DEPLOY_NAME", "deploy")
NO_PROGRESS_SECONDS = int(os.environ.get("DEPLOY_NO_PROGRESS_SECONDS", 2 * 3600))
NO_PROGRESS_ROUNDS = int(os.environ.get("DEPLOY_NO_PROGRESS_ROUNDS", 3))
EPISODE_END_SECONDS = int(os.environ.get("DEPLOY_EPISODE_END_SECONDS", 300))
EARLY_CRASH_SECONDS = int(os.environ.get("DEPLOY_EARLY_CRASH_SECONDS", 180))


def launch(pid, game, directory):
    os.makedirs(cycle.RUN_LOGS, exist_ok=True)
    command = [lib.PYTHON, "run_playthrough.py", "--remote", "--game", game, "--name", NAME, "--model", cycle.MODEL,
               "--vlm_kind", "gateway", "--max_episodes", "100000", "--record_dir", os.path.join(directory, "harness")]
    out = open(os.path.join(cycle.RUN_LOGS, f"{pid}.log"), "ab")
    process = subprocess.Popen(command, cwd=lib.HARNESS, env=dict(os.environ, ENV_SERVER_TOKEN=cycle.TOKEN),
                               stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    out.close()
    return process, " ".join(command)


class DeployController(cycle.Controller):
    def start_test(self, request):
        return {"ok": False, "error": "there are no short tests here: the game cannot be rewound, so a fix is "
                                      "judged by the next stretch of play"}

    def delete_checkpoints(self):
        return

    def first_phase(self):
        return "start"

    def phase_after_iteration(self, cycle):
        return "start"

    def phase_regress(self):
        self.state.update(phase="iteration")
        self.save()

    def run_agent(self, step, text, kinds, attempts=cycle.ATTEMPTS):
        return super().run_agent(step, text, [kind for kind in kinds if kind != "saves"], attempts)

    def phase_start(self):
        game = self.game
        self.state["pid"] = f"p{self.state['cycle']:03d}_{short(game)}"
        self.save()
        commit_leftovers("at the start of a stretch of play")
        log_lint(f"at the start of {self.pid}")
        if os.path.exists(cycle.LAUNCH_NOTE):
            os.remove(cycle.LAUNCH_NOTE)
        previous = self.previous_pid(game)
        earlier = (lib.read_json(os.path.join(lib.PLAYS, previous, "playthrough.json")) or {}) if previous else {}
        since = lib.git("log", "--oneline", f"{earlier['harness_commit']}..HEAD").splitlines() \
            if earlier.get("harness_commit") else []
        os.makedirs(self.play_dir(), exist_ok=True)
        info = {"pid": self.pid, "cycle": self.state["cycle"], "game": game,
                "from": "the start of the game" if previous is None else f"where {previous} stopped",
                "harness_commit": lib.head(), "harness_subject": lib.git("log", "-1", "--format=%s"),
                "commits_since_previous_playthrough_of_this_game": since, "model": cycle.MODEL,
                "started": time.time(), "started_utc": lib.stamp(time.time())}
        lib.write_json(self.play_dir("playthrough.json"), info)
        self.play, info["command"] = launch(self.pid, game, self.play_dir())
        lib.write_json(self.play_dir("playthrough.json"), info)
        self.state.update(phase="long", played=0, segment_started=time.time(), check=0, missed=0,
                          last_check=time.time(), launched=time.time(), advanced=False, reverted=False)
        self.save()
        log(f"stretch {self.pid} started {info['from']} on harness {info['harness_commit'][:10]}")

    def revert_round(self, error):
        start = self.state.get("round_start")
        if self.state.get("reverted") or not start or time.time() - self.state["launched"] > EARLY_CRASH_SECONDS:
            return False
        made = lib.commits_between(start)
        if not made:
            return False
        restore_harness(start)
        info = lib.read_json(self.play_dir("playthrough.json"))
        info["reverted"] = {"commits": made, "why": f"the harness crashed at launch with them ({error}), so the "
                                                    "controller reverted the whole last round of fixes"}
        info["harness_commit"] = lib.head()
        lib.write_json(self.play_dir("playthrough.json"), info)
        log(f"{self.pid}: the harness crashed at launch ({error}); reverted {len(made)} commit(s) of the last round "
            "and launching again")
        self.play, _ = launch(self.pid, self.game, self.play_dir())
        self.state.update(reverted=True, launched=time.time())
        self.save()
        return True

    def note_progress(self, since, now):
        rows = [r for r in lib.progress_records(self.pid) if since < r["t"] <= now]
        if any(lib.advanced(r) for r in rows):
            self.state.update(quiet=0, advanced=True)
        else:
            self.state["quiet"] = self.state.get("quiet", 0) + (now - since)
        self.save()

    def stop_at_episode_end(self):
        if self.play.poll() is None:
            path = self.play_dir("harness", "checkpoints.jsonl")
            size = os.path.getsize(path) if os.path.exists(path) else 0
            deadline = time.time() + EPISODE_END_SECONDS
            while time.time() < deadline and self.play.poll() is None \
                    and (os.path.getsize(path) if os.path.exists(path) else 0) == size:
                time.sleep(1)
                self.check_stop()
            log(f"{self.pid}: stopping the harness "
                + ("at the end of an episode" if time.time() < deadline else
                   f"mid-episode: no episode ended in {EPISODE_END_SECONDS}s"))
        stop_process(self.play)
        self.play = None

    def phase_long(self):
        if self.play is None:
            self.play, _ = launch(self.pid, self.game, self.play_dir())
            played = self.state["played"] + max(0.0, self.state["last_check"] - self.state["segment_started"])
            self.state.update(played=played, segment_started=time.time(), last_check=time.time(),
                              launched=time.time())
            self.save()
            log(f"stretch {self.pid} relaunched after a controller restart")
        reason = None
        final = None
        while reason is None:
            time.sleep(2)
            self.check_stop()
            if self.game in lib.cleared_games():
                reason = "the game was cleared"
            elif self.play.poll() is not None:
                error = lib.crash(os.path.join(cycle.RUN_LOGS, f"{self.pid}.log"))
                if error and self.revert_round(error):
                    continue
                reason = f"the harness crashed ({error})" if error else "the run ended by itself; see its log"
            elif self.played() >= lib.LONG_SECONDS:
                reason = f"the {lib.LONG_SECONDS // 60}-minute limit"
            elif time.time() - self.state["last_check"] >= lib.CHECK_SECONDS:
                since = self.state["last_check"]
                verdict = self.do_check()
                self.note_progress(since, self.state["last_check"])
                if self.state["quiet"] >= NO_PROGRESS_SECONDS:
                    reason = final = (f"{round(self.state['quiet'] / 60)} minutes of play with no new map, story "
                                      "event or flag")
                elif verdict == "stuck":
                    reason = "the check judged it stuck"
                elif self.state["missed"] >= cycle.MISSED_CHECKS_END:
                    reason = f"{self.state['missed']} checks in a row were not completed"
        self.stop_at_episode_end()
        if self.state.get("advanced"):
            self.state["fruitless"] = 0
        elif self.state["cycle"] > 1:
            self.state["fruitless"] = self.state.get("fruitless", 0) + 1
        info = lib.read_json(self.play_dir("playthrough.json"))
        info.update(ended=time.time(), ended_utc=lib.stamp(time.time()), end_reason=reason,
                    minutes=round(self.played() / 60, 1), checks=self.state["check"],
                    advanced=bool(self.state.get("advanced")))
        lib.write_json(self.play_dir("playthrough.json"), info)
        self.state.update(phase="review", round_start=lib.head())
        self.save()
        log(f"stretch {self.pid} ended after {info['minutes']} minutes: {reason}")
        if final is None and self.state.get("fruitless", 0) >= NO_PROGRESS_ROUNDS:
            final = (f"{self.state['fruitless']} rounds of fixes in a row were followed by no new map, story event "
                     "or flag")
        if final is not None:
            self.state["over"] = final
            self.save()
            raise Stop(f"the run is over: {final}")


def main():
    controller = DeployController()
    if controller.state.get("over"):
        log(f"this run is over ({controller.state['over']}); nothing to do")
        sys.exit(0)
    lib.lint()
    log(f"deployment controller started at cycle {controller.state['cycle']}, phase {controller.state['phase']}")
    try:
        controller.loop()
    except Stop as stop:
        log(f"stopping: {stop}")
        status = stop.status
    finally:
        stop_process(controller.play)
    sys.exit(status)


if __name__ == "__main__":
    main()
