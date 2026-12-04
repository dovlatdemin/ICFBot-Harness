"""Build and run the pinned LibreChat release on Windows."""

import hashlib
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

CONFIG = Path(__file__).resolve().parent
WORK = CONFIG.parent / ".librechat"
SOURCE = WORK / "source"
RUNTIME = Path(os.environ["LOCALAPPDATA"]) / "ICFBot"
REF = "v0.8.9"
COMMIT = "d4e85d2205c78413ee27d631d7e3b7313556f21d"
MONGO_PORT = 27081
MONGO_BUILD = "8.0.38"
NPM_BUILD = "11.12.1"
FILES = {
    "ClinicalDocument.tsx": "client/src/components/Chat/Input/ClinicalDocument.tsx",
    "HarnessMessage.tsx": "client/src/components/Chat/Messages/Content/HarnessMessage.tsx",
    "harness-chat.cjs": "api/server/routes/agents/harness-chat.cjs",
    "RehabMcpPanel.tsx": "client/src/components/SidePanel/RehabMcpPanel.tsx",
    "ClinicalSearch.tsx": "client/src/routes/ClinicalSearch.tsx",
    "clinical-route.cjs": "api/server/routes/clinical-route.cjs",
}


def run(*command, **options):
    return subprocess.run(list(map(str, command)), check=True, **options)


def download_archive(url, archive, target):
    target.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        print(f"Downloading {archive.name}...", flush=True)
        with urllib.request.urlopen(url, timeout=120) as response, archive.with_suffix(".part").open("wb") as file:
            shutil.copyfileobj(response, file)
        archive.with_suffix(".part").replace(archive)
    run("tar.exe", "-xf", archive, "-C", target)


def get_npm(node, env):
    npm = shutil.which("npm.cmd")
    if npm:
        return [npm]
    cache = RUNTIME / "npm"
    cli = cache / "package/bin/npm-cli.js"
    if not cli.exists():
        archive = cache / f"npm-{NPM_BUILD}.tgz"
        download_archive(f"https://registry.npmjs.org/npm/-/{archive.name}", archive, cache)
    for name in ("npm", "npx"):
        (cache / (name + ".cmd")).write_text(
            f'@echo off\nnode "%~dp0package\\bin\\{name}-cli.js" %*\n',
            encoding="ascii",
        )
    env["PATH"] = str(cache) + os.pathsep + env["PATH"]
    return [node, str(cli)]


def get_mongo():
    cache = RUNTIME / "mongodb"
    matches = sorted(cache.glob(f"*-{MONGO_BUILD}/bin/mongod.exe"))
    if not matches:
        archive = cache / f"mongodb-windows-x86_64-{MONGO_BUILD}.zip"
        download_archive(f"https://fastdl.mongodb.org/windows/{archive.name}", archive, cache)
        matches = sorted(cache.glob(f"*-{MONGO_BUILD}/bin/mongod.exe"))
    if not matches:
        raise RuntimeError("The MongoDB archive did not contain mongod.exe.")
    return matches[0]


def build(node, env):
    if not SOURCE.exists():
        run("git", "clone", "--depth", "1", "--branch", REF,
            "https://github.com/LibreChat-AI/LibreChat.git", SOURCE)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SOURCE, text=True).strip()
    if revision != COMMIT:
        raise RuntimeError(f"Expected LibreChat {REF} in {SOURCE}.")

    patches = [CONFIG / name for name in (
        "upstream.patch", "research-route.patch", "rehab-panel.patch", "harness-privacy.patch",
        "harness-chat.patch",
    )]
    for patch in patches:
        applied = subprocess.run(["git", "apply", "--reverse", "--check", str(patch)], cwd=SOURCE,
                                 capture_output=True, check=False)
        if applied.returncode:
            run("git", "apply", "--whitespace=nowarn", patch, cwd=SOURCE)
    for original, destination in FILES.items():
        shutil.copyfile(CONFIG / original, SOURCE / destination)

    digest = hashlib.sha256()
    for file in (*patches, *(CONFIG / original for original in FILES)):
        digest.update(file.read_bytes())
    stamp = WORK / "build.sha256"
    if (SOURCE / "client/dist/index.html").exists() and stamp.exists() and stamp.read_text() == digest.hexdigest():
        return

    npm = get_npm(node, env)
    package_stamp = WORK / "dependencies.ready"
    if not package_stamp.exists() or not (SOURCE / "node_modules").exists():
        install_env = {
            **env,
            "MONGOMS_DISABLE_POSTINSTALL": "1",
            "SCARF_ANALYTICS": "false",
        }
        run(*npm, "ci", "--prefer-offline", "--no-fund", "--no-audit", cwd=SOURCE, env=install_env)
        package_stamp.touch()
    run(*npm, "run", "frontend", cwd=SOURCE, env=env)
    stamp.write_text(digest.hexdigest())


def port_open(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def wait_for(process, port, name, timeout=120):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"{name} stopped with exit code {process.returncode}.")
        if port_open(port):
            return
        time.sleep(0.25)
    raise RuntimeError(f"{name} did not start on port {port}.")


def local_secrets(profile):
    path = profile / "secrets.json"
    if not path.exists():
        values = {key: secrets.token_hex(size) for key, size in {
            "CREDS_KEY": 32, "CREDS_IV": 16, "JWT_SECRET": 32,
            "JWT_REFRESH_SECRET": 32, "ICFBOT_BRIDGE_KEY": 32,
        }.items()}
        path.write_text(json.dumps(values), encoding="ascii")
    return json.loads(path.read_text(encoding="ascii"))


def serve(node, env, profile):
    from bridge import ADDRESS, Handler, ThreadingHTTPServer
    from rehab_tools import SSE_PORT

    mongo = get_mongo()
    db = profile / "mongo"
    db.mkdir(parents=True, exist_ok=True)
    for port in (MONGO_PORT, ADDRESS[1], SSE_PORT, 3080):
        if port_open(port):
            raise RuntimeError(f"Close the process already listening on port {port}.")

    env.update(local_secrets(profile))
    env.update({
        "NODE_ENV": "production",
        "HOST": "127.0.0.1",
        "PORT": "3080",
        "DOMAIN_CLIENT": "http://127.0.0.1:3080",
        "DOMAIN_SERVER": "http://127.0.0.1:3080",
        "APP_TITLE": "ICFBot",
        "CONFIG_PATH": str(CONFIG / "librechat.yaml"),
        "DEPLOYMENT_SKILLS_DIR": str(CONFIG / "skills"),
        "ICFBOT_RESEARCH_TOOLS": str(CONFIG / "research_tools.py"),
        "ICFBOT_REHAB_TOOLS": str(CONFIG / "rehab_tools.py"),
        "PATH": str(Path(sys.executable).parent) + os.pathsep + env["PATH"],
        "MONGO_URI": f"mongodb://127.0.0.1:{MONGO_PORT}/ICFBot",
        "ENDPOINTS": "custom,agents",
        "ALLOW_EMAIL_LOGIN": "true",
        "ALLOW_REGISTRATION": "true",
        "ALLOW_UNVERIFIED_EMAIL_LOGIN": "true",
        "ALLOW_SOCIAL_LOGIN": "false",
        "SEARCH": "false",
        "DEBUG_LOGGING": "false",
    })
    with ThreadingHTTPServer(ADDRESS, Handler) as bridge:
        bridge.bridge_key = env["ICFBOT_BRIDGE_KEY"]
        worker = threading.Thread(target=bridge.serve_forever, daemon=True)
        worker.start()
        processes = []
        try:
            for command, port, name in (
                ([mongo, "--dbpath", db, "--bind_ip", "127.0.0.1", "--port", str(MONGO_PORT),
                  "--logpath", profile / "mongo.log", "--logappend"], MONGO_PORT, "MongoDB"),
                ([sys.executable, "-X", "utf8", CONFIG / "rehab_tools.py", "--transport", "sse"],
                 SSE_PORT, "Rehab MCP SSE"),
                ([node, SOURCE / "api/server/index.js"], 3080, "LibreChat"),
            ):
                process = subprocess.Popen(list(map(str, command)), cwd=SOURCE, env=env)
                processes.append(process)
                wait_for(process, port, name, timeout=300 if port == 3080 else 120)
            print("\nICFBot: http://127.0.0.1:3080\n", flush=True)
            while all(process.poll() is None for process in processes):
                time.sleep(0.5)
            raise RuntimeError("One of the local services stopped. Check the startup output.")
        except KeyboardInterrupt:
            pass
        finally:
            for process in reversed(processes):
                if process.poll() is None:
                    process.terminate()
                process.wait()
            bridge.shutdown()


def main():
    node = shutil.which("node")
    if not node or not shutil.which("git"):
        raise RuntimeError("Install Node.js 24 LTS and Git, then run start.cmd again.")
    WORK.mkdir(exist_ok=True)
    env = os.environ.copy()
    build(node, env)
    if sys.argv[1:] != ["--build-only"]:
        serve(node, env, WORK / "local")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
