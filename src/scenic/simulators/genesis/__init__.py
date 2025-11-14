"""Interface to the Genesis physics simulator.

This interface enables running Scenic scenarios in the `Genesis` physics engine,
supporting rigid and soft body dynamics. It implements a world model in
``scenic.simulators.genesis.model`` and a simulator interface in
``scenic.simulators.genesis.simulator``.

The interface is optional and only available when the ``genesis`` package is
installed in your environment.
"""

# Only import GenesisSimulator if the genesis package is installed; otherwise the
# import would raise an exception when building documentation.
# TODO: List all dependencies + install instructions (genesis-world + OMPL + torch download)
gs = None
try:
    import genesis as gs  # type: ignore
except Exception:
    pass
if gs:
    from .simulator import GenesisSimulator
del gs