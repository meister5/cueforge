import sys

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in {"analyze", "export", "info", "--help", "-h", "--version"}:
        from cueforge.cli import main
    else:
        from cueforge.gui.app import main
    sys.exit(main())
