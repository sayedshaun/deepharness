"""A sandbox from Docker containers, for hosts where Bubblewrap is not an option."""

from __future__ import annotations

import os
import shutil
import subprocess
from functools import partial
from pathlib import Path
from uuid import uuid4

from ..errors import ConfigurationError
from ..tools.workspace import Workspace
from .base import MAX_OUTPUT, Sandbox, run_process

_START_TIMEOUT = 600


class Docker(Sandbox):
    """Runs each command in its own container from `image`, through the `docker` CLI.

    A container per command is what lets a timeout end everything the command
    started: killing `docker exec` would leave its processes running. What
    lasts between commands is a volume at `/tmp`, which is also `$HOME`,
    created on `start()` and removed on `stop()` - the same scratch space
    Bubblewrap keeps.

    The image's filesystem is read-only, the workspace read-write unless
    `writable=False`, and no other host path is mounted. Commands run as this
    process's uid and gid with no capabilities, so files they write are yours
    and the container's root user is never involved. Nothing from this
    process's environment is passed in. `max_memory_mb` and `max_processes`
    become `--memory` (with no swap) and `--pids-limit`.

    The workspace is mounted at its own absolute path, so the Docker daemon
    must be able to see it: on Docker Desktop, a directory under a shared
    folder such as `/Users`.
    """

    def __init__(
        self,
        image: str,
        workspace: Workspace | str | Path = ".",
        *,
        writable: bool = True,
        network: bool = False,
        max_output: int = MAX_OUTPUT,
        max_memory_mb: int | None = None,
        max_processes: int | None = None,
    ):
        super().__init__(workspace, max_output=max_output)
        if not image:
            raise ConfigurationError("Docker needs an image")
        if not hasattr(os, "getuid"):
            raise ConfigurationError("Docker needs a POSIX host; on Windows use WSL")
        if shutil.which("docker") is None:
            raise ConfigurationError("Docker needs the `docker` executable on PATH")
        for name, value in (
            ("max_memory_mb", max_memory_mb),
            ("max_processes", max_processes),
        ):
            if value is not None and value < 1:
                raise ConfigurationError(f"{name} must be at least 1")
        self._image = image
        self._writable = writable
        self._network = network
        self._memory = max_memory_mb
        self._processes = max_processes
        self._volume: str | None = None

    def start(self) -> None:
        if self._volume is not None:
            raise ConfigurationError("this Docker sandbox is already started")
        volume = f"deepharness-{uuid4().hex[:12]}"
        created = _docker("volume", "create", volume)
        if created.returncode != 0:
            raise ConfigurationError(
                f"Docker cannot create a volume: {created.stderr.strip()}"
            )
        self._volume = volume
        # An unreachable daemon or a missing image would otherwise look like
        # every command failing. The timeout is long enough to pull the image,
        # which the first container needs.
        probe = self._run("true", _START_TIMEOUT)
        if probe.returncode != 0:
            self.stop()
            raise ConfigurationError(
                f"Docker cannot run {self._image}: {probe.stderr.strip()}"
            )

    def stop(self) -> None:
        if self._volume is not None:
            _docker("volume", "rm", "--force", self._volume)
            self._volume = None

    def run(self, command: str, timeout: int) -> subprocess.CompletedProcess[str]:
        if self._volume is None:
            raise ConfigurationError("Docker.run outside its `with` block")
        return self._run(command, timeout)

    def _run(self, command: str, timeout: int) -> subprocess.CompletedProcess[str]:
        name = f"deepharness-{uuid4().hex[:12]}"
        root = str(self.workspace.root)
        argv = ["docker", "run", "--rm", "--init", "--name", name]
        argv += ["--user", f"{os.getuid()}:{os.getgid()}", "--env", "HOME=/tmp"]
        # Not `no-new-privileges`: snap's Docker refuses to start a container with
        # it, and with no capabilities a setuid binary gains nothing to use.
        argv += ["--read-only", "--cap-drop", "ALL"]
        argv += [] if self._network else ["--network", "none"]
        if self._memory is not None:
            argv += [f"--memory={self._memory}m", f"--memory-swap={self._memory}m"]
        if self._processes is not None:
            argv += [f"--pids-limit={self._processes}"]
        argv += ["--volume", f"{self._volume}:/tmp"]
        mount = f"{root}:{root}" if self._writable else f"{root}:{root}:ro"
        argv += ["--volume", mount, "--workdir", root]
        argv += [self._image, "sh", "-c", command]
        # Killing the client would leave the container running; removing the
        # container ends the client too.
        remove = partial(_docker, "rm", "--force", name)
        try:
            return run_process(
                argv, self.workspace.root, timeout, self._max_output, stop=remove
            )
        except BaseException:
            remove()
            raise


def _docker(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["docker", *args], capture_output=True, text=True, timeout=60, check=False
    )
