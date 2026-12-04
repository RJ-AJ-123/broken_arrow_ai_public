"""Stage 0/1: data audit and offline win-probability baseline for Broken Arrow replays.

Separate from ba_replay (parser) and ba_state (omniscient state tensors): this package only reads
the CSV tables that `python -m ba_replay.cli --stream` writes and never writes into their folders.

    python -m ba_wp.audit  --tables out/all --replays data/replays -o out/wp/audit
    python -m ba_wp.train  --config configs/wp/main.json
    python -m unittest discover -s tests -p "test_wp_*.py"
"""
__version__ = "0.1.0"
