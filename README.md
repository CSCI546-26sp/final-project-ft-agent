# REAF - Reliable Agent Execution Framework

A Reliable Agent Execution Framework.

## Scope

This repo includes the following modules:
- transaction manager
- logging service / write-ahead log
- recovery service
- verifier / commit-check path

## Layout

- `src/raef/`: Python package
- `docker/`: development container files
- `tests/`: tests
- `data/`: local development data

Recovery
pulse_monitor.py
state transition graph
** verifier/recovery path

Perf
    performance analyse
    load from db as source of truth
    time: only record non durable write/read , (i.e. only our code logic)
        recovery time
        normal logging (agent normal run) - durable write time

report writing