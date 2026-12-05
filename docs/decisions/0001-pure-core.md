# 0001: A Pure Core, With Ports and Adapters

Decided 2026-12-05.

## Decision

The package has three parts. `core` holds the logic and does no I/O. `ports` declares, as
protocols, what the core needs from the outside. `adapters` implements the ports and turns each way
of interacting (a file edit, a before and after, later a UI) into pairs.

The core and the ports import each other and the standard library modules that do no I/O. They
never import an adapter or a third-party package, and never call the builtins that do I/O.
`tests/test_architecture.py` checks this by reading the source.

## Why

- Tests never call a model. A core that can't reach one can't call one by accident
- New ways of interacting arrive as new adapters, with no change to the core. The UI comes later as
  a separate layer, and nothing in the core should have to move for it
- The test runs on every pull request; a break shows up in review

## Consequences

- Anything that needs the disk, the clock or a model goes behind a port, even where a direct call
  would be shorter
- Adding a standard library module to the core's list is a visible change, reviewed like code
