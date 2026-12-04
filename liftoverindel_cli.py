"""Installed entry point for the LiftoverIndel command."""

from runpy import run_module


def main():
    """Run the original CLI with the installed command's arguments."""
    run_module("liftover_indels", run_name="__main__", alter_sys=True)
