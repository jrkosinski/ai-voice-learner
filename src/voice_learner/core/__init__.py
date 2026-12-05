"""The core: the logic, kept pure.

Pairs come in and the voice's layers come out. Nothing here touches a file, the network or a model;
the core reaches the outside only through the protocols in `voice_learner.ports`. It imports other
core and port modules and the standard library modules listed in `tests/test_architecture.py`.
"""
