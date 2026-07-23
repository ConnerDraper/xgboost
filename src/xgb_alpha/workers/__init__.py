"""Compute-node entry points. Each worker is a thin CLI over package
functions: it reads the single RunSpec, does one unit of work, and writes
one artifact under output/.
"""
