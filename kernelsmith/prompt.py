"""KernelBench's one-shot prompt, word for word, and its rule for reading the answer."""
import re
import tomllib

from kernelsmith.bench import TASKS

FOLDER = TASKS / "prompts"


def build_prompt(task_source: str) -> str:
    """The same text as KernelBench's get_prompt_for_backend(source, "cuda", "one_shot")."""
    data = tomllib.loads((FOLDER / "prompts.toml").read_text())
    common, show = data["templates"]["common"], data["backends"]["cuda"]["backend_display"]
    example = _tidy(common["example_entry_template"]).strip().format(
        example_label="Example:", backend_display=show,
        input_code=(FOLDER / "model_ex_add.py").read_text(),
        output_code=(FOLDER / "model_new_ex_add.py").read_text(),
    )
    values = {
        "examples_intro": common["example_intro_one_shot"].strip().format(backend_display=show),
        "examples_entries": example.strip(),
        "ref_arch_src": task_source,
        "precision_display": data["precision"]["fp32"]["precision_display"],
    }
    parts = [data["shared"]["problem_statement"].format(backend_display=show)]
    parts += [_tidy(common[name]) for name in ("examples_block", "arch_block", "precision_note")]
    parts.append(data["shared"]["instruction"].format(backend_display=show))
    return ("\n".join(parts).strip() + "\n").format(**values).strip() + "\n"


def _tidy(text):
    return text.strip() + "\n"


def extract_code(answer: str):
    """The first code block, as KernelBench reads it. None if there isn't a finished one."""
    match = re.search(r"```(.*?)```", answer.strip(), re.S)
    if not match:
        return None
    code = match.group(1).strip()
    for language in ("python", "cpp"):
        if code.startswith(language):
            code = code[len(language):].strip()
    return code or None
