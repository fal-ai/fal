import io
import json
import os

import pytest

from fal.dev import config
from fal.dev.remote import fal_box

NOW = 1_800_000_000.0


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


def test_cli_keepalive_is_a_stub_that_points_at_serv_3913(box):
    code, _, err = run_cli(box, "keepalive")
    assert code == 2 and "SERV-3913" in err and "fal-box hold" in err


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
    result = call(box, "box_keepalive", {})
    assert result["isError"] is True and "SERV-3913" in result["content"][0]["text"]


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
