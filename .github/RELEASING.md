# Release a Python package

Normally, run [Create Github release](https://github.com/fal-ai/fal/actions/workflows/create-release.yaml). Choose the project directory name (`fal`, `fal_client`, or `isolate_proto`) and a version bump (`patch` by default, `minor`, or `major`).

## If the GitHub release creation job fails

Check the [releases](https://github.com/fal-ai/fal/releases) first. If the intended release already exists, follow its PyPI workflow run. If a release-creation run for the same package is still waiting, coordinate with its owner to avoid a second bump.

From a full clone of `fal-ai/fal`, use Bash and a `gh` login with permission to create releases. Set the two inputs below as you would in the workflow. These commands use the same package tag format, version arithmetic, and package-scoped release notes as [create-release.yaml](workflows/create-release.yaml). They target the fetched commit on `origin/main`.

```bash
project=isolate_proto  # Choose fal, fal_client, or isolate_proto.
bump=patch             # Choose patch, minor, or major.

(
  set -euo pipefail
  case "$project" in
    fal|fal_client|isolate_proto) ;;
    *) echo "Invalid project '$project'. Choose fal, fal_client, or isolate_proto." >&2; exit 1 ;;
  esac
  case "$bump" in
    patch|minor|major) ;;
    *) echo "Invalid bump '$bump'. Choose patch, minor, or major." >&2; exit 1 ;;
  esac

  git fetch origin main --tags
  target=$(git rev-parse origin/main)
  previous=$(git describe --tags --abbrev=0 --match "${project}_v*" "$target")
  [[ $previous =~ ^${project}_v([0-9]+)\.([0-9]+)\.([0-9]+)$ ]]
  major=${BASH_REMATCH[1]} minor=${BASH_REMATCH[2]} patch=${BASH_REMATCH[3]}
  case "$bump" in
    patch) version="$major.$minor.$((patch + 1))" ;;
    minor) version="$major.$((minor + 1)).0" ;;
    major) version="$((major + 1)).0.0" ;;
  esac

  tag="${project}_v${version}"
  notes=$(mktemp)
  trap 'rm -f "$notes"' EXIT
  git log "$previous...$target" --pretty=format:'*  %s' --reverse -- "projects/$project/" > "$notes"
  gh release create "$tag" --repo fal-ai/fal --target "$target" --title "$tag" --notes-file "$notes"
)
```

Publishing the GitHub release triggers the existing [PyPI release workflow](workflows/release.yaml), including its package-specific build, tests, and publish steps. Find the [run for your tag](https://github.com/fal-ai/fal/actions/workflows/release.yaml) and confirm that **Upload release to PyPI** succeeded and that the wheel and source distribution appear on PyPI.

If the GitHub release exists but no publish run started, dispatch the same workflow against the existing tag. Set `tag` to the actual release tag. Passing it as both the workflow ref and the input makes the build check out the tagged source.

```bash
tag=YOUR_EXISTING_RELEASE_TAG
gh workflow run release.yaml --repo fal-ai/fal --ref "$tag" -f tag="$tag"
```
