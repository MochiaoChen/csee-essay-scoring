from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor

models = {
    "deberta": (
        "microsoft/deberta-v3-base",
        "8ccc9b6f36199bec6961081d44eb72fb3f7353f3",
        "config.json pytorch_model.bin spm.model tokenizer_config.json",
    ),
    "qwen": (
        "Qwen/Qwen3-0.6B",
        "c1899de289a04d12100db370d81485cdf75e47ca",
        "config.json tokenizer.json tokenizer_config.json merges.txt vocab.json model.safetensors",
    ),
}


def fetch(job):
    name, file = job
    repo, rev, _ = models[name]
    path = Path("data") / name / file
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "curl",
            "-fsSL",
            "--retry",
            "3",
            f"https://huggingface.co/{repo}/resolve/{rev}/{file}",
            "-o",
            str(path),
        ],
        check=True,
    )
    print(path, path.stat().st_size, flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch, [(k, f) for k, v in models.items() for f in v[2].split()]))
