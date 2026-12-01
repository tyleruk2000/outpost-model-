"""Serve MLflow's installed tracking application without using its Assistant."""

import os
import sys

from local_store import HOST, LessonError, LocalStore, absolute_folder, port_number


ASSISTANT_PREFIXES = ("/api/3.0/mlflow/assistant", "/ajax-api/3.0/mlflow/assistant")
ASSISTANT_STATUS = {
    "/config": {"providers": {}, "projects": {}, "remote_access_allowed": False, "can_edit_server_settings": False},
    "/providers": {"providers": [], "resolved": None, "gateway_vendor_options": {}},
}


def tracking_application(app):
    """Answer the UI capabilities check without calling MLflow's Assistant handlers."""
    from starlette.responses import JSONResponse

    async def tracking(scope, receive, send):
        if scope["type"] == "http":
            path = scope["path"]
            for prefix in ASSISTANT_PREFIXES:
                if path == prefix or path.startswith(prefix + "/"):
                    suffix = path[len(prefix):]
                    if scope["method"] == "GET" and suffix in ASSISTANT_STATUS:
                        response = JSONResponse(ASSISTANT_STATUS[suffix])
                    else:
                        response = JSONResponse({"detail": "The Assistant is disabled in this lesson."}, status_code=403)
                    return await response(scope, receive, send)
        return await app(scope, receive, send)

    return tracking


def main():
    """Use the pinned MLflow application and the same local options as its CLI."""
    try:
        folder, port = sys.argv[1:]
        store = LocalStore(absolute_folder(folder, existing=True))
        store._check_database()
        port = port_number(port)
        environment = store.clean_environment()
        os.environ.clear()
        os.environ.update(environment)
        uri = store.sqlite_uri
        address = f"{HOST}:{port}"
        # These are the variables MLflow 3.18.0's CLI sets for its Uvicorn child.
        # With no artifact-serving flag in the clean environment, the proxy is off.
        os.environ.update({
            "_MLFLOW_SERVER_FILE_STORE": uri,
            "_MLFLOW_SERVER_REGISTRY_STORE": uri,
            "MLFLOW_SERVER_ALLOWED_HOSTS": address,
            "MLFLOW_SERVER_CORS_ALLOWED_ORIGINS": f"http://{address}",
        })
        import uvicorn
        from mlflow.server.fastapi_app import app
    except ModuleNotFoundError:
        print("Install the lesson's locked environment before starting MLflow. See its README.", file=sys.stderr)
        return 2
    except (LessonError, ValueError):
        print("Use serve.py to start a recognised local tracking folder.", file=sys.stderr)
        return 2

    # The pinned app's startup lifespan reaps shared Assistant sessions and checks
    # job executors. The lesson disables both features and needs no startup hook.
    uvicorn.run(tracking_application(app), host=HOST, port=port, workers=1, proxy_headers=False, lifespan="off")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
