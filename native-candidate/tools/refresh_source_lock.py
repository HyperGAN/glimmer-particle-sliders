"""Freeze the current Glimmer owners against the installed Git-pinned shared core."""
import argparse
import ast
import hashlib
import json
from importlib.metadata import distribution
from pathlib import Path
import pprint
import subprocess
import tomllib

ROOT = Path(__file__).resolve().parents[2]
CORE_REPOSITORY = "https://github.com/HyperGAN/particle-sliders.git"
CORE_SUBDIRECTORY = "packages/particle-sliders-core"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def files(root, excluded=()):
    for path in sorted(root.rglob("*")):
        if "__pycache__" in path.parts or path.suffix == ".pyc" or path.name in excluded:
            continue
        if path.is_symlink():
            raise ValueError(f"source closure refuses symlink: {path}")
        if path.is_file():
            yield path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--core-source", type=Path, required=True)
    args = parser.parse_args()
    core_repo = args.core_source.resolve()
    def git(*args):
        return subprocess.check_output(["git", "-C", str(core_repo), *args])

    commit = git("rev-parse", "HEAD").decode().strip()
    pinned_dependency = f"particle-sliders-core @ git+{CORE_REPOSITORY}@{commit}#subdirectory={CORE_SUBDIRECTORY}"
    for manifest in (ROOT / "pyproject.toml", ROOT / "native-candidate/pyproject.toml"):
        if pinned_dependency not in tomllib.loads(manifest.read_text())["project"]["dependencies"]:
            raise ValueError(f"the approved core commit must match {manifest.name}")

    installed = distribution("particle-sliders-core")
    direct = json.loads(installed.read_text("direct_url.json") or "{}")
    if (direct.get("vcs_info", {}).get("commit_id") != commit
            or direct.get("subdirectory") != CORE_SUBDIRECTORY
            or direct.get("url") != CORE_REPOSITORY):
        raise ValueError("install the exact core wheel before generating its closure")

    core = {}
    for package in ("particle_sliders", "concept_slider_core"):
        installed_root = Path(installed.locate_file(package))
        for path in files(installed_root):
            name = package + "/" + path.relative_to(installed_root).as_posix()
            core[name] = sha(path.read_bytes())
            if core[name] != sha(git("show", f"{commit}:{CORE_SUBDIRECTORY}/src/{name}")):
                raise ValueError("installed core source differs from Git: " + name)

    manifest_path = f"{commit}:{CORE_SUBDIRECTORY}/src/particle_sliders/engine_release.json"
    release = json.loads(git("show", manifest_path))
    if distribution("particlegan").version != release["version"]:
        raise ValueError("installed ParticleGAN differs from the shared core release lock")

    modern = ROOT / "src/glimmer_modern"
    native = ROOT / "native-candidate/src/glimmer_native"
    shared = dict(core_commit=commit, core_version=installed.version, core_repository=CORE_REPOSITORY,
                  core_subdirectory=CORE_SUBDIRECTORY, core_sources=core, pg_commit=release["source_commit"],
                  profile=release["source_profile"])
    for product, fields in (
        (modern, dict(schema="glimmer-core-recursive-source-data-lock-engine-v3",
                      status="Pinned current core and ParticleGAN release; CPU fixture only.")),
        (native, dict(schema="glimmer-native-source-lock-engine-v2", domain="continuous",
                      native_numerical_qualified=False, native_language_qualified=False)),
    ):
        sources = {p.relative_to(product).as_posix(): sha(p.read_bytes())
                   for p in files(product, excluded=("source-lock.json",))}
        index = sha(json.dumps(sources, sort_keys=True, separators=(",", ":")).encode())
        lock = dict(shared, **fields, product_sources=sources, product_sources_index_sha256=index)
        (product / "source-lock.json").write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")

    # Keep the scoped owner's explicit installed-RECORD subset for each lane.
    scoped = ROOT / "scoped/src/glimmer_scoped/baseline.py"
    assignments = (node for node in ast.parse(scoped.read_text()).body if isinstance(node, ast.Assign))
    names = {node.targets[0].id: ast.literal_eval(node.value) for node in assignments}
    output = ['"""Installed source pins for both current Glimmer lanes."""']
    for prefix, root in (("MODERN", modern), ("NATIVE", native)):
        records = {name: dict(file=name, bytes=(root / name).stat().st_size,
                              sha256=sha((root / name).read_bytes())) for name in names[prefix]}
        output.append(f"{prefix} = {pprint.pformat(records, sort_dicts=True)}")
    scoped.write_text("\n".join(output) + "\n")


if __name__ == "__main__":
    main()
