from pathlib import Path

import pytest

from fal.dev import config
from fal.dev.errors import DevError
from fal.dev.project import Project, resolve_project


def write(path: Path, contents: str) -> None:
    path.write_text(contents)


def test_nested_file_sources_resolve_where_specified(tmp_path):
    (tmp_path / ".git").mkdir()
    config_dir = tmp_path / "example"
    nested = config_dir / "nested"
    nested.mkdir(parents=True)
    write(config_dir / "fal.sandbox.toml", '[sandbox]\napp = "app.py::Model"\n')
    for folder in (tmp_path, config_dir, nested):
        write(folder / "app.py", "class Model: pass")
        write(folder / "Dockerfile", "FROM scratch")

    configured = resolve_project(nested)
    explicit = resolve_project(nested, app="app.py::Model")
    sandbox = resolve_project(nested, dockerfile="Dockerfile")

    assert configured and configured.root == config_dir
    assert explicit and explicit.root == nested
    assert sandbox and sandbox.dockerfile == nested / "Dockerfile"
    assert sandbox.root == nested


def test_returns_none_without_project_source(tmp_path):
    assert resolve_project(tmp_path) is None


def test_autodiscovers_the_only_declared_app(tmp_path):
    write(
        tmp_path / "pyproject.toml",
        "[tool.fal.apps.demo]\nref = 'src/app.py::App'\n",
    )

    project = resolve_project(tmp_path)

    assert project == Project(
        root=tmp_path,
        app="demo",
        dockerfile=None,
        serve=False,
        machine_type=None,
        idle_timeout=None,
        persistent=False,
        ssh=False,
    )


def test_reads_config_and_resolves_dockerfile_from_its_directory(tmp_path, capsys):
    dockerfile = tmp_path / "containers" / "Dockerfile"
    dockerfile.parent.mkdir()
    write(dockerfile, "FROM scratch\n")
    write(
        tmp_path / "fal.sandbox.toml",
        """[sandbox]
dockerfile = "containers/Dockerfile"
machine_type = "GPU-H100"
idle_timeout = 45
persistent = true

[features]
ssh = true
hot_reload = true
""",
    )

    project = resolve_project(tmp_path)

    assert project == Project(
        root=tmp_path,
        app=None,
        dockerfile=dockerfile,
        serve=False,
        machine_type="GPU-H100",
        idle_timeout=45,
        persistent=True,
        ssh=True,
    )
    # The old hot_reload key still loads, ignored, with a one-line warning.
    assert capsys.readouterr().err.count("hot_reload is no longer supported") == 1


def test_normalizes_machine_type(tmp_path):
    write(
        tmp_path / "fal.sandbox.toml",
        '[sandbox]\napp = "demo"\nmachine_type = "gpu-h100"\n',
    )

    project = resolve_project(tmp_path)

    assert project is not None
    assert project.machine_type == "GPU-H100"


def test_explicit_source_replaces_config_source_as_a_unit(tmp_path):
    write(tmp_path / "fal.sandbox.toml", '[sandbox]\napp = "configured"\n')

    project = resolve_project(tmp_path, app="selected")

    assert project is not None
    assert project.app == "selected"
    assert project.dockerfile is None


def test_app_uses_its_pyproject_root_while_dockerfiles_use_the_config_directory(
    tmp_path,
):
    project_root = tmp_path / "project"
    config_dir = project_root / "dev"
    config_dir.mkdir(parents=True)
    write(
        project_root / "pyproject.toml",
        "[tool.fal.apps.demo]\nref = 'app.py::App'\n",
    )
    write(config_dir / "fal.sandbox.toml", '[sandbox]\napp = "demo"\n')

    project = resolve_project(config_dir)

    assert project is not None
    assert project.root == project_root


def test_config_requires_exactly_one_source(tmp_path):
    write(
        tmp_path / "fal.sandbox.toml",
        '[sandbox]\napp = "demo"\ndockerfile = "Dockerfile"\n',
    )

    with pytest.raises(DevError, match="one source"):
        resolve_project(tmp_path)


def test_explicit_config_requires_a_source(tmp_path):
    write(tmp_path / "fal.sandbox.toml", "[sandbox]\npersistent = true\n")

    with pytest.raises(DevError, match="declare a source"):
        resolve_project(tmp_path)


def test_dockerfile_cannot_serve(tmp_path):
    dockerfile = tmp_path / "Dockerfile"
    write(dockerfile, "FROM scratch\n")
    write(
        tmp_path / "fal.sandbox.toml",
        '[sandbox]\ndockerfile = "Dockerfile"\nserve = true\n',
    )

    with pytest.raises(DevError, match="dockerfile source cannot enable serve"):
        resolve_project(tmp_path)


def test_stops_searching_at_a_git_boundary(tmp_path):
    parent = tmp_path / "parent"
    project = parent / "project"
    nested = project / "nested"
    nested.mkdir(parents=True)
    (project / ".git").mkdir()
    write(parent / "fal.sandbox.toml", '[sandbox]\napp = "outside"\n')

    assert resolve_project(nested) is None


@pytest.mark.parametrize(
    "contents, match",
    [
        ("[sandbox]\nunknown = true\n", "unknown key"),
        ("[sandbox]\nidle_timeout = true\n", "idle_timeout"),
        ("[features]\nssh = 'yes'\n", "features.ssh"),
        ("[other]\nvalue = 1\n", "unknown table"),
    ],
)
def test_config_is_strict(tmp_path, contents, match):
    write(tmp_path / "fal.sandbox.toml", contents)

    with pytest.raises(DevError, match=match):
        resolve_project(tmp_path)


def test_multiple_declared_apps_need_an_explicit_selection(tmp_path):
    write(
        tmp_path / "pyproject.toml",
        "[tool.fal.apps.one]\nref = 'one.py::App'\n"
        "[tool.fal.apps.two]\nref = 'two.py::App'\n",
    )

    with pytest.raises(DevError, match="multiple fal apps"):
        resolve_project(tmp_path)


def test_fingerprint_changes_with_resolved_settings(tmp_path):
    one = Project(tmp_path, "demo", None, False, None, None, False, False)
    two = Project(tmp_path, "demo", None, True, None, None, False, False)

    assert one.fingerprint() == one.fingerprint()
    assert one.fingerprint() != two.fingerprint()


def test_fingerprint_matches_boxes_saved_before_hot_reload_was_removed():
    # Hash from the CLI that still had hot_reload (always False for real boxes).
    # If this changes, every existing project box fails `fal sandbox up`.
    project = Project(Path("/repo"), "app.py::App", None, True, "L", 30, True, True)

    assert project.fingerprint() == (
        "e8f143ebb30175aad6681989bf426fbb268732057f4ec9b5234a978ada58940b"
    )


def test_box_token_location_matches_deployed_boxes():
    # Boxes deployed before the rename still write and check these exact values.
    assert config.BOX_TOKEN_FILE == "/tmp/devbox-hot-token"
    assert config.BOX_TOKEN_HEADER == "X-Devbox-Hot-Token"
