"""Personal AI Assistant package and repository command entry point."""


def main() -> None:
    import argparse
    from importlib.metadata import version

    parser = argparse.ArgumentParser(
        prog="personal-ai-assistant",
        description="Production-oriented hybrid AI assistant.",
        epilog=("From the repository root: run 'docker compose up -d --build' "
                "for the local inference API, or 'uv run python "
                "examples/application_demo.py --mode chat' for a local demo. "
                "See README.md for prerequisites and configuration."),
    )
    parser.add_argument("--version", action="version", version="%(prog)s " + version("personal-ai-assistant"))
    parser.parse_args()
    parser.print_help()
