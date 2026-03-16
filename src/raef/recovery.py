"""Recovery service module for RAEF.

Define restart-time recovery logic that inspects pending operations, probes
external state, and decides whether to replay or finalize a request.
"""
