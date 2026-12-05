"""The ports: what the core needs from the outside, declared as protocols.

Each outside dependency of the core (the model, the voice store, the clock, etc...) is a protocol
here, with a real implementation in `voice_learner.adapters` and a fake one in the tests. The ports
follow the core's import rules.
"""
