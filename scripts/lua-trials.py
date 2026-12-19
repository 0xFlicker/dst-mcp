"""Run the existing client fixtures in native Lua 5.3 for fast iteration.

Install lupa in a local Python environment. This exercises the client policy
against scripted observations. Only npm test runs the JavaScript assertions.
"""
import argparse
import json
from pathlib import Path
import subprocess
import time
import zipfile

from lupa.lua53 import LuaRuntime

ROOT = Path(__file__).resolve().parents[1]
SUITES = ("sandbox", "ruins-combat", "cooking", "gameplay")


def sources():
    game = subprocess.check_output(
        ["node", "--input-type=module", "-e",
         "import {gameContents} from './scripts/paths.mjs'; console.log(gameContents())"],
        cwd=ROOT, encoding="utf-8",
    ).strip()
    mod = ROOT / "mod"
    modules = mod / "scripts" / "dst_mcp"
    with zipfile.ZipFile(Path(game) / "data" / "databundles" / "scripts.zip") as archive:
        return {
            b"DST_JSON_SOURCE": archive.read("scripts/json.lua"),
            b"DST_SCRAPBOOK_SOURCE": archive.read("scripts/screens/redux/scrapbookdata.lua"),
            b"DST_MOD_SOURCE": (mod / "modmain.lua").read_bytes(),
            b"DST_MOD_INFO": (mod / "modinfo.lua").read_bytes(),
            b"DST_COMBAT_SOURCE": (modules / "combat.lua").read_bytes(),
            b"DST_COOKING_SOURCE": (modules / "cooking.lua").read_bytes(),
        }


def run(suite, inputs):
    start = time.perf_counter()
    runtime = LuaRuntime(encoding=None, register_builtins=False, register_eval=False)
    env = runtime.globals()
    for name, data in inputs.items():
        env[name] = data
    for name in (["sandbox"] if suite == "sandbox" else ["sandbox", suite]):
        path = ROOT / "test" / f"mod-{name}.lua"
        runtime.execute(path.read_bytes(), name=f"@test/{path.name}".encode(), mode="t")
    if not len(env.TEST_PAYLOADS):
        raise RuntimeError(f"{suite} produced no sandbox packets")
    for index, data in env.TEST_PAYLOADS.items():
        if json.loads(data)["observation"].get("observation_failed"):
            raise RuntimeError(f"{suite} packet {index} reported an observation failure")
    print(f"{suite} passed in {time.perf_counter()-start:.3f} s "
          f"with {len(env.TEST_PAYLOADS)} packets including startup", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", nargs="?", choices=(*SUITES, "all"), default="all")
    selected = parser.parse_args().suite
    inputs = sources()
    for suite in SUITES if selected == "all" else [selected]:
        run(suite, inputs)
