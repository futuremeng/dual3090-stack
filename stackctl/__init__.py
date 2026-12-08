"""stackctl — schedule a shared GPU/CPU box between realtime and bursty model services.

Scheduling, not integration: stackctl never imports, wraps or vendors a model
service. A service is a TOML declaration of how to start it, which CPU tier it
belongs to, and how to tell whether it is busy. The gate daemon reads those
declarations and decides who runs when.
"""

__version__ = "0.1.0"