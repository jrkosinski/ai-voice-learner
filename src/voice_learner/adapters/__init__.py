"""The adapters: the only code that touches files, the network or a model.

An adapter either implements a port (the Claude model, the voice folder on disk) or turns a way of
interacting into pairs (a file edit, a before and after). Adapters may import the core and the
ports; the core and the ports never import an adapter.
"""
