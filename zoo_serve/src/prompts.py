from src.schemas import LogState


def build_instruction(num_lines: str, state: LogState, component: str) -> str:
    """
    Build the instruction that the model was fine-tuned on. This MUST be kept
    in sync with `build_sft_dataset` in zoo_stream.
    """
    return (
        f"Generate a sequence of {num_lines} ZooKeeper cluster log lines "
        f"representing a {state.value} state for component group '{component}'."
    )
