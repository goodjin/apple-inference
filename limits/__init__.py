"""Resource admission control for the Apple inference engine.

Card A06 (docs/engine/tasks/A.md): record memory pressure, available memory,
swap, available disk and per-process usage; admit or refuse new loads based on
an explicit projected peak, rollback headroom and current pressure.

This package is offline and standard-library only. It performs no network
access, starts no stress test, kills no process and touches no service
configuration. Measured system data and simulated inputs are kept strictly
separate.
"""
