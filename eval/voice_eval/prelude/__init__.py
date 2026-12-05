"""PRELUDE's benchmark, ported to run against this package's writing.

PRELUDE (Gao, Taymanov, Salinas, Mineiro and Misra, NeurIPS 2024; `github.com/gao-g/prelude`,
commit 85c3061) measures how much a simulated user edits what an agent writes. Each user has a
hidden preference tied to the source of the article it's given. It judges the agent's text against
that preference, rewrites the text to suit it when it isn't satisfied, and the cost is the edit
distance between the two, in tokens.

The tasks' prompts, the users' preferences, the sources and the way they're sampled are PRELUDE's,
under its MIT license (`LICENSE` beside this file). Where this port departs from it, the module
that departs says so, and `eval/README.md` lists every departure.
"""
