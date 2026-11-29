import sys
from pathlib import Path

# Ensure project root is always in sys.path for test discovery
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# Compatibility patch for gradio_client bool additionalProperties
try:
    import gradio_client.utils as client_utils

    _orig_json_schema = client_utils._json_schema_to_python_type

    def _safe_json_schema(schema, defs):
        if isinstance(schema, bool):
            return "Any"
        return _orig_json_schema(schema, defs)

    client_utils._json_schema_to_python_type = _safe_json_schema
except ImportError:
    pass
