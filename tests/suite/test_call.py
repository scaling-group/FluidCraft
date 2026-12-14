"""`fluidcraft call` and `fluidcraft session`: every agent tool from a shell."""

import json
import urllib.error
import urllib.request

import pytest

from fluidcraft.agent import call, run_page, session
from fluidcraft.agent.tools import Toolbox


def test_arguments_as_pairs_or_one_json_object():
    assert call.parse_arguments(['{"target": "a.toml", "option": "C"}']) == {"target": "a.toml", "option": "C"}
    assert call.parse_arguments(["target=a.toml", "quick=true", "n=4"]) == {"target": "a.toml", "quick": True, "n": 4}
    assert call.parse_arguments([]) == {}
    with pytest.raises(ValueError):
        call.parse_arguments(["no-equals-sign"])


def test_a_tool_is_called_by_its_name_and_its_level_holds(tmp_path):
    tb = Toolbox(root=tmp_path, workdir=tmp_path / "jobs", level=0)
    out = call.invoke(tb, "case_info", {"case": "cylinder-re100-2d"})
    assert "cylinder" in json.dumps(out, default=str)
    with pytest.raises(KeyError):
        call.invoke(tb, "case_new", {"anchor": "cylinder-re100-2d", "name": "x"})     # a level-1 tool at level 0
    with pytest.raises(Exception):
        call.invoke(tb, "case_info", {"case": "Not An Id!"})                        # checked against the signature


def test_a_call_goes_through_the_running_session(tmp_path, capsys):
    work = tmp_path / "jobs"
    tb = Toolbox(root=tmp_path, workdir=work, level=0)
    seen = []

    def answer(name, args):
        seen.append((name, args))
        return call.invoke(tb, name, args)

    httpd, url = run_page.serve(work, tmp_path, 0, token="T0K", call=answer)
    try:
        session.claim(work, "fluidcraft session", url=url, level=0)
        rec = session.owner(work)
        assert rec is None                     # this process itself: a call here would run in-process
        # as another process sees it: the recorded URL takes the call
        code, out = call._post(url, "case_info", {"case": "cylinder-re100-2d"}, 60)
        assert code == 200 and "cylinder" in json.dumps(out) and seen[-1][0] == "case_info"
        code, out = call._post(url, "no_such_tool", {}, 60)
        assert code == 404 and "no tool" in out["error"]
        bad = url.replace("token=T0K", "token=nope")
        code, out = call._post(bad, "case_info", {"case": "cylinder-re100-2d"}, 60)
        assert code == 403
        # a page without the call endpoint refuses it
        h2, u2 = run_page.serve(tmp_path / "other", tmp_path, 0, token="T0K")
        try:
            code, out = call._post(u2, "case_info", {}, 60)
            assert code == 501
        finally:
            h2.shutdown()
    finally:
        httpd.shutdown()


def test_a_call_from_another_origin_is_refused(tmp_path):
    httpd, url = run_page.serve(tmp_path / "jobs", tmp_path, 0, token="T0K", call=lambda n, a: {"ok": True})
    try:
        port = httpd.server_address[1]
        req = urllib.request.Request(f"http://127.0.0.1:{port}/api/call", method="POST",
                                     data=json.dumps({"tool": "x", "args": {}}).encode(),
                                     headers={"Content-Type": "application/json", "Origin": "http://evil.example",
                                              "X-FluidCraft-Token": "T0K"})
        with pytest.raises(urllib.error.HTTPError) as ex:
            urllib.request.urlopen(req, timeout=30)
        assert ex.value.code == 403
    finally:
        httpd.shutdown()


def test_without_a_session_the_call_runs_here(tmp_path, capsys):
    rc = call.main(["case_info", "case=cylinder-re100-2d", "--root", str(tmp_path)])
    assert rc == 0
    assert "cylinder" in capsys.readouterr().out
    rc = call.main(["--list", "--root", str(tmp_path)])
    names = {t["name"] for t in json.loads(capsys.readouterr().out)}
    assert {"design", "run_design", "look", "session_events"} <= names


def test_the_console_command_hands_every_option_to_session_and_call(tmp_path, capsys):
    from fluidcraft import cli

    assert cli.main(["call", "--list", "--scope", "spec", "--root", str(tmp_path)]) == 0
    assert "case_new" in {t["name"] for t in json.loads(capsys.readouterr().out)}
    with pytest.raises(SystemExit):
        cli.main(["session", "--help"])
    assert "--max-jobs" in capsys.readouterr().out


def test_a_session_on_another_machine_counts_while_its_page_answers(tmp_path, monkeypatch):
    import json as _json
    import socket

    work = tmp_path / "jobs"
    httpd, url = run_page.serve(work, tmp_path, 0, token="T0K", call=lambda n, a: {"ok": n})
    try:
        work.mkdir(parents=True, exist_ok=True)
        rec = {"pid": 999999, "host": socket.gethostname() + "-gpu-node", "what": "fluidcraft session", "url": url}
        (work / session.OWNER).write_text(_json.dumps(rec), encoding="utf-8")
        assert session.owner(work)["url"] == url               # another host: its page answers, so it runs
        rec["url"] = url.replace(str(httpd.server_address[1]), "1")
        (work / session.OWNER).write_text(_json.dumps(rec), encoding="utf-8")
        assert session.owner(work) is None                     # its page does not answer: gone
    finally:
        httpd.shutdown()
