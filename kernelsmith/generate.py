"""Asks the model for kernels, on a Mac: python -m kernelsmith.generate

Only writes text. The answers are never run here, because nothing on the Mac would
contain them. Saves after every batch, and skips finished batches when run again.
"""
import argparse
import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from kernelsmith.bench import load_tasks
from kernelsmith.phase2_tasks import append_row, read_rows
from kernelsmith.prompt import build_prompt
from kernelsmith.split import load_split


@dataclass(frozen=True)
class Settings:
    """The sampling values its authors suggest without thinking, except the presence penalty.

    They suggest 1.5. On the three control tasks (all training side) with two seeds, that
    left 4 of 6 answers broken or cut off, and 0 left none. Code has to repeat words.
    """
    model: str = "Qwen/Qwen3.5-9B"
    revision: str = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
    thinking: bool = False
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    presence_penalty: float = 0.0
    max_tokens: int = 8192
    batch_size: int = 8


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def run(out_dir, task_ids, seeds, settings, make_writer):
    """`make_writer(settings)` returns a function: (prompts, seed) -> [(text, tokens, finish)]"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    chosen, path = asdict(settings), out_dir / "settings.json"
    if path.exists() and json.loads(path.read_text()) != chosen:
        raise SystemExit(f"{path} has other settings. Use a new --out folder.")
    path.write_text(json.dumps(chosen, indent=1) + "\n")

    tasks, answers, write = load_tasks(), out_dir / "answers.jsonl", None
    done = {(r["id"], r["seed"]) for r in read_rows(answers)}
    batches = [(seed, n, task_ids[n:n + settings.batch_size])
               for seed in seeds for n in range(0, len(task_ids), settings.batch_size)]
    for count, (seed, n, ids) in enumerate(batches, 1):
        if all((i, seed) in done for i in ids):
            continue
        write = write or make_writer(settings)
        began, prompts = time.time(), [build_prompt(tasks[i].source) for i in ids]
        # The random seed depends on the batch alone, so a resumed run gives the same answers.
        for i, prompt, (text, tokens, finish) in zip(ids, prompts, write(prompts, seed * 10_000 + n)):
            if (i, seed) not in done:
                append_row(answers, {"id": i, "seed": seed, "prompt": sha(prompt), "tokens": tokens,
                                     "finish": finish, "answer": text})
        print(f"[batch {count}/{len(batches)}] seed {seed}: {', '.join(ids)} ({time.time() - began:.0f} s)", flush=True)


def presence_penalty(amount: float, prompt_length: int):
    """Lowers the score of every token the answer has used so far.

    mlx-lm's own version also counts the prompt, and forgets tokens after a while.
    """
    def process(tokens, logits):
        used = tokens[prompt_length:]
        if used.size:
            logits[:, used] -= amount
        return logits
    return process


def mlx_writer(settings):
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.generate import BatchGenerator
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = load(settings.model, revision=settings.revision)

    def write(prompts, seed):
        mx.random.seed(seed)
        tokens = [tokenizer.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                                enable_thinking=settings.thinking) for p in prompts]
        generator = BatchGenerator(
            model, stop_tokens=[[t] for t in tokenizer.eos_token_ids], completion_batch_size=len(prompts),
            prefill_batch_size=len(prompts),
            sampler=make_sampler(settings.temperature, top_p=settings.top_p, top_k=settings.top_k))
        try:
            uids = generator.insert(
                tokens, [settings.max_tokens] * len(tokens),
                logits_processors=[[presence_penalty(settings.presence_penalty, len(t))]
                                   if settings.presence_penalty else [] for t in tokens])
            written, finish = {u: [] for u in uids}, {}
            while replies := generator.next_generated():
                for r in replies:
                    if r.finish_reason != "stop":
                        written[r.uid].append(r.token)
                    if r.finish_reason:
                        finish[r.uid] = r.finish_reason
        finally:
            generator.close()
        return [(tokenizer.decode(written[u]), len(written[u]), finish[u]) for u in uids]

    return write


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results/phase2")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--tasks", nargs="+", help="task ids. The default is the held-out set.")
    args = parser.parse_args()
    run(args.out, args.tasks or load_split()["held_out"], args.seeds, Settings(), mlx_writer)
