import os, tempfile
os.environ.setdefault("CUEFORGE_DATA_DIR", tempfile.mkdtemp(prefix="cueforge-test-"))
