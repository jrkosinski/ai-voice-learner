# Changelog

Every release, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/). The release workflow publishes a version's section as
its GitHub release notes.

## [Unreleased]

### Added

- Dependabot: weekly grouped updates for the Python packages, the GitHub Actions and the pre-commit
  hooks, each release a week old first
- A secret scan: gitleaks on staged changes at commit time, and on the whole history in CI

## [0.0.1] - 2026-12-05

The first release, to prove the release pipeline. Nothing works yet.

### Added

- The package skeleton: a pure core, ports and adapters, and a test that holds the core pure
- CI on every pull request: the pre-commit hooks, a wheel build, and the tests on every supported
  Python version
- The release workflow: a version tag publishes to PyPI through trusted publishing and creates the
  GitHub release

[Unreleased]: https://github.com/jrkosinski/ai-voice-learner/compare/v0.0.1...HEAD
[0.0.1]: https://github.com/jrkosinski/ai-voice-learner/releases/tag/v0.0.1
