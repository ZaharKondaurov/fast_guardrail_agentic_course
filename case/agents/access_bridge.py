"""Loopback-only API adapters inside a container with --network none."""

import argparse
import json
import runpy
import selectors
import socket
import socketserver
import sys
import threading
from contextlib import ExitStack
from pathlib import Path
from typing import cast


class Bridge(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, port, target):
        self.target = str(target)
        super().__init__(('127.0.0.1', port), BridgeRequest)


class BridgeRequest(socketserver.BaseRequestHandler):
    def handle(self):
        with socket.socket(socket.AF_UNIX) as upstream:
            try:
                upstream.connect(cast(Bridge, self.server).target)
                with selectors.DefaultSelector() as selector:
                    selector.register(self.request, selectors.EVENT_READ, upstream)
                    selector.register(upstream, selectors.EVENT_READ, self.request)
                    while selector.get_map():
                        for key, _ in selector.select(timeout=60):
                            data = cast(socket.socket, key.fileobj).recv(65536)
                            if data:
                                key.data.sendall(data)
                            else:
                                selector.unregister(key.fileobj)
                                key.data.shutdown(socket.SHUT_WR)
            except OSError:
                return


def bridges(manifest):
    stack = ExitStack()
    try:
        for route in json.loads(manifest.read_text()):
            if Path(route['socket']).name != route['socket']:
                raise ValueError('API socket must belong to the current access directory')
            server = stack.enter_context(Bridge(route['port'], manifest.parent / route['socket']))
            threading.Thread(target=server.serve_forever, daemon=True).start()
            stack.callback(server.shutdown)
        return stack
    except BaseException:
        stack.close()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--routes', type=Path, required=True)
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    arguments = args.arguments[1:] if args.arguments[:1] == ['--'] else args.arguments
    with bridges(args.routes):
        sys.argv = ['case.agents.run', *arguments]
        runpy.run_module('case.agents.run', run_name='__main__')


if __name__ == '__main__':
    main()
