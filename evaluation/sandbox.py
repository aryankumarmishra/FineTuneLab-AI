"""Private offline evaluator. Never mount a Docker socket into the web application."""

import json
import os
import subprocess
import uuid

IMAGE = os.getenv(
    "SANDBOX_IMAGE",
    "python:3.12-alpine@sha256:c5ba3deef00c7758561a0f03c26f44f10589263d40e732b8748e0d1f38f6dd89",
)
# The child has bounded resources, no network, no host mounts and throws its stdout away.
HARNESS = """import contextlib,io,json,sys,ast
p=json.load(sys.stdin)
code=p['code']
try:
    tree=ast.parse(code)
except SyntaxError:
    print(json.dumps({'syntax':False,'named':False,'passed':False}))
    sys.exit(0)
named=any(isinstance(n,ast.FunctionDef) and n.name==p['function'] for n in tree.body)
passed=False
try:
    with open('/dev/null','w') as sink,contextlib.redirect_stdout(sink),contextlib.redirect_stderr(sink):
        ns={}
        exec(compile(tree,'candidate','exec'),ns)
        if p.get('assertion'):
            exec(p['assertion'],ns)
            passed=True
        else:
            passed=ns[p['function']](*p['args'])==p['expected']
except BaseException:
    pass
print(json.dumps({'syntax':True,'named':named,'passed':bool(passed)}))
"""


def verify_sandbox():
    subprocess.run(
        ["docker", "image", "inspect", IMAGE],
        stdout=subprocess.DEVNULL,
        check=True,
        timeout=20,
    )


def run_case(code, fn, args=None, expected=None, assertion=None):
    name = "ftl-eval-" + uuid.uuid4().hex
    cmd = [
        "docker",
        "run",
        "--rm",
        "--pull=never",
        "--name",
        name,
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=16",
        "--memory=96m",
        "--memory-swap=96m",
        "--cpus=0.5",
        "--ulimit",
        "nofile=32:32",
        "--log-driver=none",
        "--user",
        "65534:65534",
        "-i",
        IMAGE,
        "python",
        "-I",
        "-B",
        "-c",
        HARNESS,
    ]
    payload = json.dumps(
        dict(code=code, function=fn, args=args, expected=expected, assertion=assertion)
    )
    # A pipe reader caps output even if a candidate writes directly to file descriptor 1.
    import threading

    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    )
    captured = bytearray()

    def read():
        while block := proc.stdout.read(512):
            if len(captured) < 4096:
                captured.extend(block)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    try:
        proc.stdin.write(payload.encode())
        proc.stdin.close()
        rc = proc.wait(timeout=12)
        reader.join(timeout=1)
        if rc == 125:
            raise RuntimeError("Docker could not start the isolated test container")
        if rc == 0 and len(captured) < 4096:
            try:
                result = json.loads(captured)
                if all(type(result[k]) is bool for k in ("syntax", "named", "passed")):
                    return result
            except (ValueError, KeyError, TypeError):
                pass
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=10)
    return {"syntax": False, "named": False, "passed": False}
