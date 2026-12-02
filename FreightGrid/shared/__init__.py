"""Shared layer: unified schemas, constants, validators and the central DataManager.

Nothing in this package imports ``freight_operations``, ``transport_network`` or ``dsa_lab``,
so every module can depend on it without creating circular imports.
"""
