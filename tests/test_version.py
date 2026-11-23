import json

from ctfilter.utils.version import code_version


def test_code_version_of_this_checkout():
    # git checkout locally; unzipped bundle (BUNDLE_INFO.json in cwd) on Colab; "unknown" for
    # a copy without git metadata (e.g. a repository downloaded as a ZIP)
    v = code_version()
    assert v["source"] in {"git", "bundle", "unknown"}
    if v["source"] == "git":
        assert len(v["git_commit"]) == 40


def test_code_version_bundle_in_cwd(tmp_path, monkeypatch):
    # root outside any git repo and without BUNDLE_INFO.json (like site-packages on Colab)
    root = tmp_path / "site-packages"
    root.mkdir()
    bundle = tmp_path / "code"
    bundle.mkdir()
    (bundle / "BUNDLE_INFO.json").write_text(json.dumps({"git_commit": "abc", "git_dirty": True}))
    monkeypatch.chdir(bundle)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    assert code_version(root) == {"git_commit": "abc", "git_dirty": True, "source": "bundle"}


def test_code_version_unknown(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    assert code_version(tmp_path)["source"] == "unknown"
