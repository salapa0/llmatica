"""Settings: LLMATICA_* names, with the 1.x CLAUDEMATICA_* names still read, and the old output folder kept."""

from llmatica import env


def test_new_names_win_and_old_names_still_work(monkeypatch):
    monkeypatch.delenv("LLMATICA_SAVES_DIR", raising=False)
    monkeypatch.setenv("CLAUDEMATICA_SAVES_DIR", "old")
    assert env.get("SAVES_DIR") == "old"
    monkeypatch.setenv("LLMATICA_SAVES_DIR", "new")
    assert env.get("SAVES_DIR") == "new"
    assert env.get("NOT_SET_ANYWHERE", "dflt") == "dflt"


def test_an_existing_claudematica_folder_keeps_being_used(tmp_path):
    assert env.output_folder(tmp_path) == tmp_path / "llmatica"  # fresh install
    (tmp_path / "claudematica").mkdir()
    assert env.output_folder(tmp_path) == tmp_path / "claudematica"  # saves, rules and preferences stay put
    (tmp_path / "llmatica").mkdir()
    assert env.output_folder(tmp_path) == tmp_path / "llmatica"


def test_a_1x_calibration_file_is_still_read(tmp_path):
    import json

    from llmatica import versions

    (tmp_path / ".claudematica_versions.json").write_text(json.dumps(
        {"minecraft_data_version": 4999, "litematic_version": 7, "litematic_subversion": 1,
         "palette_format": "legacy", "source": "old"}))
    assert versions.load_calibration(tmp_path).minecraft_data_version == 4999
    assert versions.CALIBRATION_FILE == ".llmatica_versions.json"
