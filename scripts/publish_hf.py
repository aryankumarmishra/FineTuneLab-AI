"""Publish to an explicit Hugging Face namespace using the operator's own Hub login."""

import argparse
import tempfile
from pathlib import Path


def main():
    from huggingface_hub import HfApi
    from inference.model import tokenizer_for
    import json
    import shutil

    p = argparse.ArgumentParser()
    p.add_argument("--adapter-repo", required=True)
    p.add_argument("--space-repo", required=True)
    p.add_argument(
        "--adapter", type=Path, default=Path("artifacts/runs/cpu-smoke-01/adapter")
    )
    args = p.parse_args()
    api = HfApi()
    api.whoami()
    model = json.loads((args.adapter / "adapter_config.json").read_text())[
        "base_model_name_or_path"
    ]
    with tempfile.TemporaryDirectory() as tmp:
        bundle = Path(tmp) / "adapter"
        shutil.copytree(args.adapter, bundle)
        tokenizer_for(model).save_pretrained(bundle)
        api.create_repo(args.adapter_repo, repo_type="model", exist_ok=True)
        api.upload_folder(repo_id=args.adapter_repo, folder_path=bundle)
    api.create_repo(
        args.space_repo, repo_type="space", space_sdk="docker", exist_ok=True
    )
    # Use only version-controlled files. Avoid sending local caches, logs or secrets.
    import subprocess

    paths = subprocess.check_output(["git", "ls-files", "-z"]).decode().split("\0")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in filter(None, paths):
            if Path(name).is_file():
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(name, target)
        card = root / "README.md"
        card.write_text(
            "---\ntitle: FineTuneLab AI\nsdk: docker\napp_port: 7860\n---\n\n"
            + card.read_text()
        )
        dockerfile = root / "Dockerfile"
        dockerfile.write_text(
            dockerfile.read_text().replace("ARG PROFILE=recorded", "ARG PROFILE=live")
        )
        api.add_space_variable(args.space_repo, "MODEL_ID", model)
        api.add_space_variable(args.space_repo, "ADAPTER_PATH", str(args.adapter))
        api.add_space_variable(args.space_repo, "INFERENCE_MODE", "live")
        api.upload_folder(repo_id=args.space_repo, repo_type="space", folder_path=root)


if __name__ == "__main__":
    main()
