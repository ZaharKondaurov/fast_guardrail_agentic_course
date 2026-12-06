"""Train HTTP service inside its dedicated split namespace."""

import os
from pathlib import Path

import uvicorn


def require_isolation():
    host_namespace = Path('/run/ar12/host-netns')
    if (os.environ.get('AR12_EVALUATOR_ISOLATED') != '1' or not host_namespace.is_file()
            or os.readlink('/proc/self/ns/net') == host_namespace.read_text()
            or not Path('/run/ar12/runner.sock').is_socket()):
        raise RuntimeError('Start the evaluator through the isolated operator launcher')


def main():
    require_isolation()
    from case.evaluation.train import TrainSettings, create_app
    uvicorn.run(create_app(TrainSettings.from_env()), uds=os.environ['AR12_HTTP_SOCKET'],
                access_log=False)


if __name__ == '__main__':
    main()
