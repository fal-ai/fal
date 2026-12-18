import http.client
import io
import json
import os
import urllib.error
import urllib.request

import pytest

from fal.dev import config
from fal.dev.remote import fal_box

NOW = 1_800_000_000.0


def _no_network(*args, **kwargs):
    raise AssertionError("no HTTP call expected")


class FakeHttp:
    """Stands in for the HTTP layer: answers with `status, payload`, or raises."""

    def __init__(self, status=200, payload=None, error=None):
        self.status, self.payload, self.error = status, payload, error
        self.calls = []

    def __call__(self, method, url, headers, body, timeout):
        self.calls.append((method, url, headers, body))
        if self.error:
            raise self.error
        return self.status, self.payload


def hold_payload(remaining=3600, by="agent:runner-abc"):
    return {
        "runner_id": "runner-abc",
        "hold_remaining_seconds": remaining,
        "hold_set_by": by if remaining else None,
        "hold_set_at": "2026-12-18T10:00:00Z" if remaining else None,
    }


TOKEN = "tok-SECRET-123"


def platform_box(box, http, **env):
    box._env = {"FAL_RUNNER_TOKEN": TOKEN, **env}
    box._http = http
    return box


@pytest.fixture
def box(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    return fal_box.Box(
        hold_file=tmp_path / "hold",
        idle_file=tmp_path / "idle.json",
        save_stamp=tmp_path / "stamp",
        work_pending=tmp_path / "pending",
        name_file=tmp_path / "name.json",
        outputs_dir=work / "outputs",
        clock=lambda: NOW,
        hostname=lambda: "runner-abc",
        machine=lambda: {"type": "XS"},
        env={},
        http=_no_network,
    )


def write_idle(box, last_active, reasons=(), idle_minutes=60):
    box.idle_file.write_text(
        json.dumps(
            {
                "last_active": last_active,
                "idle_minutes": idle_minutes,
                "reasons": list(reasons),
            }
        )
    )
    # The watchdog rewrites the file every tick: it was just written.
    os.utime(box.idle_file, (NOW, NOW))


def test_duration_parses_hours_minutes_and_seconds():
    assert fal_box.parse_duration("2") == 7200
    assert fal_box.parse_duration("1.5h") == 5400
    assert fal_box.parse_duration("90m") == 5400
    assert fal_box.parse_duration("30s") == 30


@pytest.mark.parametrize("bad", ["", "abc", "0", "-1h", "999h", "nan", "inf"])
def test_duration_rejects_nonsense_and_over_the_cap(bad):
    with pytest.raises(fal_box.BoxError):
        fal_box.parse_duration(bad)


def test_status_counts_down_idle_time(box):
    write_idle(box, NOW - 20 * 60)
    status = box.status()
    assert status["runner_id"] == "runner-abc"
    assert status["machine"] == {"type": "XS"}
    assert status["idle"]["state"] == "counting"
    assert status["idle"]["seconds_left"] == 40 * 60
    assert status["hold"] == {"active": False, "until": None, "seconds_left": 0}


def test_status_says_active_with_the_reason_while_something_runs(box):
    write_idle(box, NOW, reasons=["SSH session"])
    idle = box.status()["idle"]
    assert idle["state"] == "active"
    assert idle["reasons"] == ["SSH session"]
    assert idle["seconds_left"] == 3600


def test_status_idle_unknown_without_a_fresh_watchdog_file(box):
    assert box.status()["idle"]["state"] == "unknown"
    write_idle(box, NOW - 100)
    # Written, but long ago: the watchdog is not running.
    os.utime(box.idle_file, (NOW - 1000, NOW - 1000))
    assert box.status()["idle"]["state"] == "unknown"


def test_status_reports_hold_and_work_save_time(box):
    box.hold_file.write_text(str(NOW + 3600))
    box.save_stamp.touch()
    os.utime(box.save_stamp, (NOW - 90, NOW - 90))
    status = box.status()
    assert status["hold"] == {"active": True, "until": NOW + 3600, "seconds_left": 3600}
    assert status["idle"]["state"] == "held"
    assert status["work"] == {
        "saved_at": NOW - 90,
        "seconds_ago": 90,
        "pending": False,
        "saves_blocked": False,
    }


def test_status_work_pending_and_never_saved(box):
    box.work_pending.touch()
    assert box.status()["work"] == {
        "saved_at": None,
        "seconds_ago": None,
        "pending": True,
        "saves_blocked": False,
    }


def test_expired_hold_is_not_active(box):
    box.hold_file.write_text(str(NOW - 5))
    assert box.status()["hold"]["active"] is False


def test_hold_writes_the_until_time(box):
    result = box.hold(7200)
    assert result == {"held": True, "until": NOW + 7200, "kept_longer": False}
    assert float(box.hold_file.read_text()) == NOW + 7200


def test_hold_keeps_a_longer_existing_hold(box):
    box.hold(7200)
    result = box.hold(60)
    assert result["kept_longer"] is True
    assert result["until"] == NOW + 7200
    assert float(box.hold_file.read_text()) == NOW + 7200


def test_release_clears_and_reports_whether_one_was_set(box):
    box.hold(60)
    assert box.release() == {"released": True}
    assert not box.hold_file.exists()
    assert box.release() == {"released": False}


def test_release_of_an_expired_hold_says_none_was_set(box):
    box.hold_file.write_text(str(NOW - 5))
    assert box.release() == {"released": False}


def test_name_set_get_and_clear(box):
    assert box.name() == {"name": None}
    result = box.name("lr-3e-4")
    assert result["name"] == "lr-3e-4"
    assert box.name() == {"name": "lr-3e-4", "set_by": "agent", "set_at": NOW}
    assert box.name("") == {"name": None}
    assert not box.name_file.exists()


@pytest.mark.parametrize("bad", ["has space", "-lead", "x" * 41, "a/b", "../x"])
def test_name_rejects_bad_labels(box, bad):
    with pytest.raises(fal_box.BoxError):
        box.name(bad)


def test_status_includes_the_name(box):
    box.name("exp-1")
    assert box.status()["name"] == "exp-1"


def test_publish_copies_into_outputs_and_logs_an_event(box, tmp_path):
    src = tmp_path / "result.json"
    src.write_text('{"loss": 0.1}')
    box.name("exp-1")
    result = box.publish(str(src))
    dest = box.outputs_dir / "result.json"
    assert dest.read_text() == '{"loss": 0.1}'
    assert result["path"] == str(dest)
    assert result["size"] == len('{"loss": 0.1}')
    event = json.loads((box.outputs_dir / config.OUTPUTS_EVENTS_FILE).read_text())
    assert event["file"] == "result.json"
    assert event["runner_id"] == "runner-abc"
    assert event["runner_name"] == "exp-1"
    assert event["published_at"] == NOW


def test_publish_with_a_name_and_collision_rules(box, tmp_path):
    src = tmp_path / "a.txt"
    src.write_text("one")
    box.publish(str(src), name="b.txt")
    src.write_text("two")
    with pytest.raises(fal_box.BoxError, match="already"):
        box.publish(str(src), name="b.txt")
    box.publish(str(src), name="b.txt", force=True)
    assert (box.outputs_dir / "b.txt").read_text() == "two"


@pytest.mark.parametrize("bad", ["../x", "a/b", ".events.jsonl", ".hidden", ""])
def test_publish_rejects_names_that_escape_or_clobber_the_log(box, tmp_path, bad):
    src = tmp_path / "a.txt"
    src.write_text("x")
    with pytest.raises(fal_box.BoxError):
        box.publish(str(src), name=bad)


def test_publish_rejects_missing_files_and_directories(box, tmp_path):
    with pytest.raises(fal_box.BoxError, match="not a file"):
        box.publish(str(tmp_path / "nope"))
    with pytest.raises(fal_box.BoxError, match="not a file"):
        box.publish(str(tmp_path))


def test_publish_refuses_to_publish_from_the_outputs_folder_onto_itself(box):
    box.outputs_dir.mkdir()
    f = box.outputs_dir / "x"
    f.write_text("x")
    with pytest.raises(fal_box.BoxError, match="already"):
        box.publish(str(f))


def run_cli(box, *argv):
    out, err = io.StringIO(), io.StringIO()
    code = fal_box.main(list(argv), box=box, out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def test_cli_status_json_and_text(box):
    write_idle(box, NOW - 60)
    code, out, _ = run_cli(box, "status", "--json")
    assert code == 0 and json.loads(out)["runner_id"] == "runner-abc"
    code, out, _ = run_cli(box, "status")
    assert code == 0 and "runner-abc" in out and "59m" in out


def test_cli_hold_release_name_publish(box, tmp_path):
    assert run_cli(box, "hold", "2h")[0] == 0
    assert box.status()["hold"]["active"]
    assert run_cli(box, "release")[0] == 0
    assert not box.status()["hold"]["active"]
    assert run_cli(box, "name", "exp-2")[0] == 0
    assert box.name()["name"] == "exp-2"
    src = tmp_path / "r.txt"
    src.write_text("x")
    assert run_cli(box, "outputs", "publish", str(src))[0] == 0
    assert (box.outputs_dir / "r.txt").exists()


def test_cli_errors_exit_nonzero_with_a_message(box):
    code, _, err = run_cli(box, "hold", "nonsense")
    assert code == 1 and "duration" in err
    code, _, err = run_cli(box, "outputs", "publish", "/no/such/file")
    assert code == 1 and "not a file" in err


def test_cli_keepalive_without_a_token_falls_back_to_the_local_hold(box):
    code, out, err = run_cli(box, "keepalive", "1h")
    assert code == 0 and "FAL_RUNNER_TOKEN is not set" in err and "held until" in out
    assert box.status()["hold"]["active"]
    code, out, err = run_cli(box, "keepalive")
    assert code == 0 and "local hold until" in out and "not set" in err
    code, out, _ = run_cli(box, "keepalive", "--release")
    assert code == 0 and "hold cleared" in out
    assert not box.status()["hold"]["active"]


def test_cli_keepalive_get_shows_hold_who_and_caps(box):
    http = FakeHttp(payload=hold_payload(5400, "person-1"))
    code, out, err = run_cli(platform_box(box, http), "keepalive")
    assert code == 0 and not err
    assert "1h30m" in out and "a person (person-1)" in out
    assert "2h00m per call" in out and "8h00m from runner start" in out
    ((method, url, headers, body),) = http.calls
    assert (method, body) == ("GET", None)
    assert url == "https://rest.alpha.fal.ai/runners/self/lifecycle"
    assert headers["Authorization"] == f"Runner {TOKEN}"


def test_cli_keepalive_get_when_not_held(box):
    http = FakeHttp(payload=hold_payload(None))
    code, out, _ = run_cli(platform_box(box, http), "keepalive")
    assert code == 0 and "no platform hold" in out


def test_cli_keepalive_put_sends_seconds(box):
    http = FakeHttp(payload=hold_payload(5400))
    code, out, _ = run_cli(platform_box(box, http), "keepalive", "90m")
    assert code == 0 and "this runner's agent" in out
    assert http.calls[0][0] == "PUT" and http.calls[0][3] == {"hold_for_seconds": 5400}


def test_keepalive_put_is_capped_at_two_hours_with_a_message(box):
    http = FakeHttp(payload=hold_payload(7200))
    code, out, _ = run_cli(platform_box(box, http), "keepalive", "6h")
    assert code == 0 and "capped at 2h00m" in out and "ask a person" in out
    assert http.calls[0][3] == {"hold_for_seconds": 7200}


def test_keepalive_put_leaves_a_persons_hold_and_says_so(box):
    http = FakeHttp(payload=hold_payload(1800, "person-1"))
    result = platform_box(box, http).keepalive(3600)
    assert result["left_unchanged"] is True
    assert "left unchanged" in result["message"]


def test_keepalive_release_deletes(box):
    http = FakeHttp(payload=hold_payload(None))
    code, out, _ = run_cli(platform_box(box, http), "keepalive", "--release")
    assert code == 0 and "released" in out and http.calls[0][0] == "DELETE"


def test_keepalive_release_409_explains_that_a_persons_hold_wins(box):
    http = FakeHttp(409, {"detail": "someone else holds it"})
    code, _, err = run_cli(platform_box(box, http), "keepalive", "--release")
    assert code == 1 and "person's hold" in err and "wins" in err


def test_keepalive_put_409_means_the_runner_is_stopping(box):
    http = FakeHttp(409, {"detail": "runner is stopping"})
    code, _, err = run_cli(platform_box(box, http), "keepalive", "1h")
    assert code == 1 and "stopping" in err


@pytest.mark.parametrize(
    "status, fragment",
    [
        (401, "rejected this runner's credential"),
        (404, "no longer has this runner"),
        (422, "ask a person"),
        (503, "retry"),
        (500, "unexpected answer 500"),
    ],
)
def test_keepalive_failures_exit_nonzero_in_plain_words(box, status, fragment):
    http = FakeHttp(status, {"detail": "d"})
    code, _, err = run_cli(platform_box(box, http), "keepalive", "1h")
    assert code == 1 and fragment in err
    assert TOKEN not in err


def test_keepalive_unreachable_platform_is_a_box_error_without_the_token(box):
    http = FakeHttp(error=fal_box.BoxError("cannot reach the fal platform (down)"))
    code, _, err = run_cli(platform_box(box, http), "keepalive")
    assert code == 1 and "cannot reach" in err and TOKEN not in err


def test_keepalive_rejects_duration_with_release(box):
    code, _, err = run_cli(
        platform_box(box, FakeHttp()), "keepalive", "1h", "--release"
    )
    assert code == 1 and "not both" in err


def test_rest_url_follows_the_sdk_host_env():
    assert fal_box.rest_url({}) == "https://rest.alpha.fal.ai"
    assert fal_box.rest_url({"FAL_HOST": "api.alpha.fal.ai"}) == (
        "https://rest.alpha.fal.ai"
    )
    assert fal_box.rest_url({"FAL_GRPC_HOST": "pr9.api.preview.fal.dev"}) == (
        "https://pr9.rest.preview.fal.dev"
    )
    assert fal_box.rest_url(
        {"FAL_REST_HOST": "rest.x.fal.dev", "FAL_HOST": "api.alpha.fal.ai"}
    ) == ("https://rest.x.fal.dev")


def test_http_layer_maps_errors_and_never_leaks_the_token(monkeypatch):
    def boom(self, request, timeout=None):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", boom)
    with pytest.raises(fal_box.BoxError, match="connection refused") as info:
        fal_box._http(
            "GET", "https://h/x", {"Authorization": f"Runner {TOKEN}"}, None, 1
        )
    assert TOKEN not in str(info.value)

    def http_error(self, request, timeout=None):
        raise urllib.error.HTTPError(
            "https://h/x", 409, "Conflict", {}, io.BytesIO(b'{"detail": "held"}')
        )

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", http_error)
    assert fal_box._http("DELETE", "https://h/x", {}, None, 1) == (
        409,
        {"detail": "held"},
    )


def test_status_folds_in_the_platform_hold(box):
    http = FakeHttp(payload=hold_payload(1800, "person-1"))
    status = platform_box(box, http).status()
    assert status["platform_hold"]["available"] is True
    assert status["platform_hold"]["hold_set_by"] == "person-1"
    code, out, _ = run_cli(box, "status")
    assert code == 0 and "platform hold: held for 30m more" in out


def test_status_survives_a_platform_failure(box):
    status = platform_box(box, FakeHttp(401, {})).status()
    assert status["platform_hold"]["available"] is False
    assert "rejected" in status["platform_hold"]["reason"]
    status = platform_box(box, FakeHttp(error=fal_box.BoxError("down"))).status()
    assert status["platform_hold"] == {"available": False, "reason": "down"}


def test_status_without_a_token_makes_no_call(box):
    assert box.status()["platform_hold"]["available"] is False


def rpc(box, *messages):
    stdin = io.StringIO("".join(json.dumps(m) + "\n" for m in messages))
    stdout = io.StringIO()
    fal_box.serve(box, stdin, stdout)
    return [json.loads(line) for line in stdout.getvalue().splitlines()]


def test_mcp_initialize_and_list_tools(box):
    replies = rpc(
        box,
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    )
    assert len(replies) == 2  # a notification gets no reply
    assert replies[0]["result"]["serverInfo"]["name"] == "fal-box"
    assert "tools" in replies[0]["result"]["capabilities"]
    names = {t["name"] for t in replies[1]["result"]["tools"]}
    assert names == {
        "box_status",
        "box_hold",
        "box_release",
        "box_name",
        "box_outputs_publish",
        "box_keepalive",
    }
    for tool in replies[1]["result"]["tools"]:
        assert tool["inputSchema"]["type"] == "object"


def call(box, name, arguments):
    (reply,) = rpc(
        box,
        {
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        },
    )
    return reply["result"]


def test_mcp_tools_call_runs_the_tools(box, tmp_path):
    result = call(box, "box_hold", {"duration": "1h"})
    assert not result.get("isError")
    assert json.loads(result["content"][0]["text"])["held"] is True
    assert box.status()["hold"]["active"]
    assert call(box, "box_name", {"name": "e3"})["content"]
    assert box.name()["name"] == "e3"
    src = tmp_path / "f.txt"
    src.write_text("x")
    call(box, "box_outputs_publish", {"path": str(src)})
    assert (box.outputs_dir / "f.txt").exists()
    status = json.loads(call(box, "box_status", {})["content"][0]["text"])
    assert status["name"] == "e3"
    assert call(box, "box_release", {})["content"]


def test_mcp_tool_errors_are_results_not_protocol_errors(box):
    result = call(box, "box_hold", {"duration": "bogus"})
    assert result["isError"] is True
    assert "duration" in result["content"][0]["text"]
    result = call(
        platform_box(box, FakeHttp(409, {})), "box_keepalive", {"release": True}
    )
    assert result["isError"] is True and "person's hold" in result["content"][0]["text"]


def test_mcp_keepalive_get_put_and_fallback(box):
    http = FakeHttp(payload=hold_payload(600))
    result = call(platform_box(box, http), "box_keepalive", {})
    body = json.loads(result["content"][0]["text"])
    assert not result.get("isError") and body["hold_remaining_seconds"] == 600
    call(box, "box_keepalive", {"duration": "10h"})
    assert http.calls[-1][3] == {"hold_for_seconds": 7200}
    box._env = {}
    result = call(box, "box_keepalive", {"duration": "1h"})
    body = json.loads(result["content"][0]["text"])
    assert body["source"] == "local" and "FAL_RUNNER_TOKEN" in body["reason"]
    assert box.status()["hold"]["active"]


def test_mcp_unknown_method_and_tool(box):
    (reply,) = rpc(box, {"jsonrpc": "2.0", "id": 1, "method": "nope"})
    assert reply["error"]["code"] == -32601
    (reply,) = rpc(
        box,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "nope", "arguments": {}},
        },
    )
    assert reply["error"]["code"] == -32602


def test_mcp_survives_garbage_lines(box):
    stdin = io.StringIO(
        "not json\n" + json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}) + "\n"
    )
    stdout = io.StringIO()
    fal_box.serve(box, stdin, stdout)
    lines = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert lines[0]["error"]["code"] == -32700
    assert lines[1]["result"] == {}


def test_register_mcp_merges_without_clobbering(tmp_path):
    claude = tmp_path / ".claude.json"
    claude.write_text(
        json.dumps({"numStartups": 3, "mcpServers": {"x": {"command": "y"}}})
    )
    omp = tmp_path / "omp" / "mcp.json"
    problems = fal_box.register_mcp([claude, omp], "/usr/local/bin/fal-box")
    assert problems == []
    data = json.loads(claude.read_text())
    assert data["numStartups"] == 3 and data["mcpServers"]["x"] == {"command": "y"}
    assert data["mcpServers"]["fal-box"] == {
        "type": "stdio",
        "command": "/usr/local/bin/fal-box",
        "args": ["mcp"],
    }
    assert json.loads(omp.read_text())["mcpServers"]["fal-box"]["args"] == ["mcp"]
    # Idempotent.
    fal_box.register_mcp([claude, omp], "/usr/local/bin/fal-box")
    assert json.loads(claude.read_text()) == data


def test_register_mcp_leaves_an_unreadable_config_alone(tmp_path):
    claude = tmp_path / ".claude.json"
    claude.write_text("{not json")
    problems = fal_box.register_mcp([claude], "/usr/local/bin/fal-box")
    assert len(problems) == 1 and str(claude) in problems[0]
    assert claude.read_text() == "{not json"


def test_publish_refuses_while_work_is_still_being_restored(box, tmp_path):
    src = tmp_path / "a.txt"
    src.write_text("x")
    box.work_pending.touch()
    with pytest.raises(fal_box.BoxError, match="restored"):
        box.publish(str(src))
    assert not box.outputs_dir.exists()


def test_mcp_survives_a_malformed_tools_call(box):
    replies = rpc(
        box,
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": "x"},
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": ["a"]},
        },
        {"jsonrpc": "2.0", "id": 3, "method": "ping"},
    )
    assert [r["id"] for r in replies] == [1, 2, 3]
    assert replies[0]["error"]["code"] == -32603
    assert replies[2]["result"] == {}


def test_cli_reports_os_errors_without_a_traceback(box, tmp_path):
    src = tmp_path / "a.txt"
    src.write_text("x")
    code, _, err = run_cli(box, "outputs", "publish", str(src), "--name", "x" * 300)
    assert code == 1 and err.startswith("fal-box:")


def test_register_mcp_keeps_the_config_file_mode(tmp_path):
    claude = tmp_path / ".claude.json"
    claude.write_text("{}")
    claude.chmod(0o600)
    fal_box.register_mcp([claude], "/usr/local/bin/fal-box")
    assert (claude.stat().st_mode & 0o777) == 0o600


def test_status_flags_blocked_saves(box, tmp_path):
    box.saves_blocked = tmp_path / "blocked"
    box.saves_blocked.touch()
    assert box.status()["work"]["saves_blocked"] is True
    code, out, _ = run_cli(box, "status")
    assert "saves are blocked" in out


def test_status_text_when_held_and_the_watchdog_is_silent(box):
    box.hold(60)
    code, out, _ = run_cli(box, "status")
    assert "held (the idle watchdog has not reported)" in out


def test_publish_never_replaces_without_force_even_if_the_file_appears_late(
    box, tmp_path, monkeypatch
):
    src = tmp_path / "a.txt"
    src.write_text("mine")
    real_exists = fal_box.Path.exists

    def late(self):  # another publish lands after the existence check
        if self.name == "a.txt" and self.parent == box.outputs_dir:
            box.outputs_dir.mkdir(exist_ok=True)
            (box.outputs_dir / "a.txt").write_text("theirs")
            monkeypatch.setattr(fal_box.Path, "exists", real_exists)
            return False
        return real_exists(self)

    monkeypatch.setattr(fal_box.Path, "exists", late)
    with pytest.raises(fal_box.BoxError, match="already"):
        box.publish(str(src))
    assert (box.outputs_dir / "a.txt").read_text() == "theirs"


def test_mcp_initialize_echoes_a_supported_protocol_version(box):
    (reply,) = rpc(
        box,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2024-11-05"},
        },
    )
    assert reply["result"]["protocolVersion"] == "2024-11-05"


def test_blocked_saves_advice_says_restore_by_hand_first(box, tmp_path):
    box.saves_blocked = tmp_path / "blocked"
    box.saves_blocked.touch()
    _, out, _ = run_cli(box, "status")
    assert "restore it by hand first" in out and "fal sandbox down" not in out


def test_a_gpu_query_failure_is_unknown_not_no_gpu(monkeypatch):
    monkeypatch.setattr(fal_box.signals, "gpus", lambda: ([], "driver timeout"))
    machine = fal_box._machine()
    assert machine["gpus"] is None and machine["gpu_error"] == "driver timeout"
    monkeypatch.setattr(fal_box.signals, "gpus", lambda: ([], None))
    assert fal_box._machine()["gpus"] == []


def test_publish_leaves_no_temp_files_and_survives_a_stale_one(box, tmp_path):
    src = tmp_path / "a.txt"
    src.write_text("new")
    box.outputs_dir.mkdir()
    stale = box.outputs_dir / ".publish-1.tmp"
    stale.write_text("partial")
    box.publish(str(src))
    leftovers = [p.name for p in box.outputs_dir.glob(".publish-*")]
    assert leftovers == [".publish-1.tmp"]
    assert (box.outputs_dir / "a.txt").read_text() == "new"


def test_published_files_keep_the_source_mode(box, tmp_path):
    src = tmp_path / "a.txt"
    src.write_text("x")
    src.chmod(0o644)
    box.publish(str(src))
    assert (box.outputs_dir / "a.txt").stat().st_mode & 0o777 == 0o644


def test_machine_reports_limits_the_box_can_see():
    machine = fal_box._machine()
    assert machine["cpus"] and "memory_gib" in machine


def test_http_layer_never_follows_redirects_or_leaks_odd_errors(monkeypatch):
    assert fal_box._NoRedirect().redirect_request() is None

    def broken(self, request, timeout=None):
        raise http.client.IncompleteRead(b"x")

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", broken)
    with pytest.raises(fal_box.BoxError, match="cannot talk"):
        fal_box._http("GET", "https://h/x", {}, None, 1)

    def bad_header(self, request, timeout=None):
        raise ValueError(f"Invalid header value Runner {TOKEN}")

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", bad_header)
    with pytest.raises(fal_box.BoxError) as info:
        fal_box._http("GET", "https://h/x", {}, None, 1)
    assert TOKEN not in str(info.value)


def test_a_token_with_a_trailing_newline_is_stripped(box):
    http = FakeHttp(payload=hold_payload(60))
    box._env, box._http = {"FAL_RUNNER_TOKEN": f"{TOKEN}\n"}, http
    box.keepalive()
    assert http.calls[0][2]["Authorization"] == f"Runner {TOKEN}"


def test_status_get_uses_a_short_timeout_and_survives_any_exception(box):
    calls = []

    def http(method, url, headers, body, timeout):
        calls.append(timeout)
        raise RuntimeError(f"surprise {TOKEN}")

    status = platform_box(box, http).status()
    assert calls == [fal_box.STATUS_TIMEOUT_SECONDS]
    assert status["platform_hold"] == {
        "available": False,
        "reason": "platform check failed",
    }


def test_a_non_numeric_remaining_is_treated_as_not_held(box):
    http = FakeHttp(payload={"hold_remaining_seconds": "soon"})
    assert platform_box(box, http).keepalive()["held"] is False


def test_rest_url_uses_a_host_without_an_api_label_as_is():
    assert fal_box.rest_url({"FAL_HOST": "localhost:50051"}) == (
        "https://localhost:50051"
    )


def test_short_holds_show_seconds(box):
    http = FakeHttp(payload=hold_payload(30))
    assert "30s more" in platform_box(box, http).keepalive()["message"]


def test_keepalive_mirrors_an_agent_hold_into_the_local_hold_for_the_watchdog(box):
    http = FakeHttp(payload=hold_payload(1800))
    platform_box(box, http).keepalive(3600)
    assert box._hold_until() == NOW + 1800
    box._http = FakeHttp(payload=hold_payload(None))
    box.keepalive(release=True)
    assert box._hold_until() is None


def test_keepalive_does_not_mirror_a_persons_hold(box):
    platform_box(box, FakeHttp(payload=hold_payload(1800, "person-1"))).keepalive(60)
    assert box._hold_until() is None
