import os
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> None:
    artifacts = Path(sys.argv[1]).resolve()
    wheels = list(artifacts.glob("*.whl"))
    sources = list(artifacts.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sources) != 1:
        raise SystemExit("Expected exactly one wheel and one source distribution")

    with tempfile.TemporaryDirectory(prefix="pagedcore-packaging-") as directory:
        root = Path(directory)
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env["HF_HUB_OFFLINE"] = "1"
        for name, artifact in (("wheel", wheels[0]), ("sdist", sources[0])):
            venv = root / name
            subprocess.run(["uv", "venv", "--python", sys.executable, str(venv)], check=True)
            subprocess.run(
                [
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    str(venv),
                    f"{artifact}[cpu]",
                    "--extra-index-url",
                    "https://download.pytorch.org/whl/cpu",
                    "--index-strategy",
                    "unsafe-best-match",
                ],
                check=True,
                env=env,
            )
            binary = venv / ("Scripts" if os.name == "nt" else "bin")
            python = binary / ("python.exe" if os.name == "nt" else "python")
            cli = binary / ("pagedcore.exe" if os.name == "nt" else "pagedcore")
            subprocess.run(
                [
                    str(python),
                    "-I",
                    "-c",
                    "from pathlib import Path; import pagedcore; "
                    "from pagedcore.config import load_config; "
                    "assert 'site-packages' in Path(pagedcore.__file__).resolve().parts; "
                    "load_config()",
                ],
                check=True,
                cwd=root,
                env=env,
            )
            for arguments in (("--help",), ("env",)):
                subprocess.run([str(cli), *arguments], check=True, cwd=root, env=env)


if __name__ == "__main__":
    main()
