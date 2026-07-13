"""Compute-node entry points. Each worker is a thin CLI over package
functions: it resolves an ExperimentSpec by name, does one unit of work,
and writes one artifact under output/<experiment>/.
"""
