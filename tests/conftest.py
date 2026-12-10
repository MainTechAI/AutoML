"""Shared test setup."""
import os

# Starlette's TestClient calls the app as http://testserver. The studio answers only to the host names in
# server.ALLOWED_HOSTS (127.0.0.1 and localhost when it really runs); this adds the test client's name, and has to
# be set before any test imports automl_studio.server.
os.environ.setdefault("AUTOML_STUDIO_TEST_HOST", "testserver")

# A PyTorch build that the desktop app downloaded into the real studio folder (Settings > Runtime) must not leak
# into the tests through sys.path; the tests of automl_studio.runtimes switch it back on with a temporary folder.
os.environ.setdefault("AUTOML_STUDIO_RUNTIME", "off")
