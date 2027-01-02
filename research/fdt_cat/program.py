"""A finite bit-machine and independently checked execution receipts.

The machine executes an immutable instruction sequence.  A receipt establishes
what happened under that sequence and its supplied inputs.  Changing an output
elsewhere in a structural model does not change what this receipt establishes.

``fuel_exhausted`` means that this run stopped at its resource bound.  It makes
no claim about whether an unrestricted run would halt.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json


MAX_CODE_LENGTH = 256
MAX_INPUT_LENGTH = 64
MAX_FUEL = 10_000

_NO_ARGUMENT = frozenset({"NOT", "NOP", "HALT"})
_BIT_ARGUMENT = frozenset({"CONST", "XOR"})
_JUMPS = frozenset({"JZ", "JMP"})
_OPS = _NO_ARGUMENT | _BIT_ARGUMENT | _JUMPS | {"INPUT"}


def _is_int(value: object) -> bool:
    """Booleans are deliberately excluded from machine integers."""
    return type(value) is int


@dataclass(frozen=True)
class Instruction:
    op: str
    arg: int | None = None

    def __post_init__(self) -> None:
        if type(self.op) is not str or self.op not in _OPS:
            raise ValueError("unknown instruction")
        if self.op in _NO_ARGUMENT:
            if self.arg is not None:
                raise ValueError(f"{self.op} takes no argument")
        elif not _is_int(self.arg):
            raise ValueError(f"{self.op} requires an integer argument")
        elif self.op in _BIT_ARGUMENT and self.arg not in (0, 1):
            raise ValueError(f"{self.op} requires a bit")
        elif self.op == "INPUT" and not 0 <= self.arg < MAX_INPUT_LENGTH:
            raise ValueError("INPUT index is out of range")
        elif self.op in _JUMPS and not 0 <= self.arg < MAX_CODE_LENGTH:
            raise ValueError("jump target is out of range")


def _validate_program(program: Program) -> None:
    if type(program) is not Program:
        raise ValueError("expected a Program")
    if type(program.name) is not str or not program.name:
        raise ValueError("program name must be a nonempty string")
    if type(program.code) is not tuple or not 1 <= len(program.code) <= MAX_CODE_LENGTH:
        raise ValueError("code must be a tuple of 1 to 256 instructions")
    for instruction in program.code:
        if type(instruction) is not Instruction:
            raise ValueError("code contains a non-instruction")
        instruction.__post_init__()
        if instruction.op in _JUMPS and instruction.arg >= len(program.code):
            raise ValueError("jump target is outside this program")


@dataclass(frozen=True)
class Program:
    name: str
    code: tuple[Instruction, ...]

    def __post_init__(self) -> None:
        _validate_program(self)

    @property
    def digest(self) -> str:
        """Content identity of the instructions, independent of their label."""
        canonical = json.dumps(
            [[instruction.op, instruction.arg] for instruction in self.code],
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("ascii")
        return sha256(canonical).hexdigest()

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "code": [asdict(instruction) for instruction in self.code],
            "sha256": self.digest,
        }


@dataclass(frozen=True)
class Step:
    """One attempted instruction, indexed from one."""

    index: int
    pc_before: int
    register_before: int
    op: str
    arg: int | None
    pc_after: int
    register_after: int
    halted: bool = False
    fault: str | None = None


@dataclass(frozen=True)
class Execution:
    status: str
    output: int | None
    steps: int
    trace: tuple[Step, ...]
    program_hash: str
    inputs: tuple[int, ...]
    fuel: int
    fault: str | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def _validate_inputs(inputs: tuple[int, ...]) -> None:
    if type(inputs) is not tuple or len(inputs) > MAX_INPUT_LENGTH:
        raise ValueError("inputs must be a tuple containing at most 64 bits")
    if any(not _is_int(bit) or bit not in (0, 1) for bit in inputs):
        raise ValueError("each input must be an integer bit")


def _validate_fuel(fuel: int) -> None:
    if not _is_int(fuel) or not 0 <= fuel <= MAX_FUEL:
        raise ValueError("fuel must be an integer between 0 and 10000")


def execute(program: Program, inputs: tuple[int, ...], fuel: int = 128) -> Execution:
    """Execute at most ``fuel`` instructions without evaluating external code.

    An attempted INPUT with a missing input consumes one instruction and faults.
    Fetching outside the program faults without consuming an instruction.  A
    fetch is attempted only while fuel remains.  HALT consumes one instruction
    and leaves the program counter at its own address.
    """
    _validate_program(program)
    _validate_inputs(inputs)
    _validate_fuel(fuel)
    pc, register = 0, 0
    trace: list[Step] = []
    program_hash = program.digest

    def finish(status: str, output: int | None = None, fault: str | None = None) -> Execution:
        return Execution(status, output, len(trace), tuple(trace), program_hash, inputs, fuel, fault)

    while len(trace) < fuel:
        if not 0 <= pc < len(program.code):
            return finish("fault", fault="pc_out_of_range")
        instruction = program.code[pc]
        before_pc, before_register = pc, register
        op, arg = instruction.op, instruction.arg
        halted, fault = False, None

        if op == "CONST":
            register, pc = arg, pc + 1
        elif op == "INPUT":
            if arg >= len(inputs):
                fault = "input_out_of_range"
            else:
                register, pc = inputs[arg], pc + 1
        elif op == "XOR":
            register, pc = register ^ arg, pc + 1
        elif op == "NOT":
            register, pc = 1 - register, pc + 1
        elif op == "NOP":
            pc += 1
        elif op == "JZ":
            pc = arg if register == 0 else pc + 1
        elif op == "JMP":
            pc = arg
        elif op == "HALT":
            halted = True

        trace.append(Step(len(trace) + 1, before_pc, before_register, op, arg, pc, register, halted, fault))
        if halted:
            return finish("halted", register)
        if fault is not None:
            return finish("fault", fault=fault)

    return finish("fuel_exhausted")


def _step_has_valid_types(step: Step) -> bool:
    if type(step) is not Step:
        return False
    if not all(_is_int(value) for value in (
        step.index, step.pc_before, step.register_before, step.pc_after, step.register_after
    )):
        return False
    if step.register_before not in (0, 1) or step.register_after not in (0, 1):
        return False
    if type(step.op) is not str or (step.arg is not None and not _is_int(step.arg)):
        return False
    if type(step.halted) is not bool:
        return False
    return step.fault is None or (type(step.fault) is str and step.fault == "input_out_of_range")


def verify_execution(program: Program, inputs: tuple[int, ...], receipt: Execution) -> bool:
    """Check a receipt through local transition equations, without execute().

    The verifier starts from the specified initial state, validates every
    transition against the supplied code, then validates its terminal claim.
    Invalid or malformed receipts return False.
    """
    try:
        _validate_program(program)
        _validate_inputs(inputs)
        if type(receipt) is not Execution:
            return False
        _validate_inputs(receipt.inputs)
        _validate_fuel(receipt.fuel)
        if type(receipt.program_hash) is not str or receipt.program_hash != program.digest:
            return False
        if receipt.inputs != inputs:
            return False
        if type(receipt.status) is not str or receipt.status not in {"halted", "fuel_exhausted", "fault"}:
            return False
        if type(receipt.trace) is not tuple or not _is_int(receipt.steps):
            return False
        if receipt.steps != len(receipt.trace) or not 0 <= receipt.steps <= receipt.fuel:
            return False
        if receipt.output is not None and (not _is_int(receipt.output) or receipt.output not in (0, 1)):
            return False
        if receipt.fault is not None and (
            type(receipt.fault) is not str or receipt.fault not in {"input_out_of_range", "pc_out_of_range"}
        ):
            return False

        pc, register = 0, 0
        terminal_status, terminal_fault = None, None
        for index, step in enumerate(receipt.trace, 1):
            if terminal_status is not None or not _step_has_valid_types(step):
                return False
            if step.index != index or step.pc_before != pc or step.register_before != register:
                return False
            if not 0 <= pc < len(program.code):
                return False
            instruction = program.code[pc]
            if (step.op, step.arg) != (instruction.op, instruction.arg):
                return False

            # This checker is intentionally separate from the executor's state
            # updates. Each expected after-state follows its local equation.
            expected_pc, expected_register = pc + 1, register
            expected_halted, expected_fault = False, None
            if instruction.op in {"CONST", "INPUT"}:
                if instruction.op == "CONST":
                    expected_register = instruction.arg
                elif instruction.arg < len(inputs):
                    expected_register = inputs[instruction.arg]
                else:
                    expected_pc, expected_fault = pc, "input_out_of_range"
            elif instruction.op in {"NOT", "XOR"}:
                bit_to_flip = 1 if instruction.op == "NOT" else instruction.arg
                expected_register = (register + bit_to_flip) % 2
            elif instruction.op in {"JMP", "JZ"}:
                if instruction.op == "JMP" or register == 0:
                    expected_pc = instruction.arg
            elif instruction.op == "HALT":
                expected_pc, expected_halted = pc, True
            elif instruction.op != "NOP":
                return False

            if (step.pc_after, step.register_after, step.halted, step.fault) != (
                expected_pc, expected_register, expected_halted, expected_fault
            ):
                return False
            pc, register = step.pc_after, step.register_after
            if expected_halted:
                terminal_status = "halted"
            elif expected_fault is not None:
                terminal_status, terminal_fault = "fault", expected_fault

        if terminal_status == "halted":
            return receipt.status == "halted" and receipt.output == register and receipt.fault is None
        if terminal_status == "fault":
            return receipt.status == "fault" and receipt.output is None and receipt.fault == terminal_fault
        if receipt.steps == receipt.fuel:
            return receipt.status == "fuel_exhausted" and receipt.output is None and receipt.fault is None
        if not 0 <= pc < len(program.code):
            return receipt.status == "fault" and receipt.output is None and receipt.fault == "pc_out_of_range"
        return False
    except (ValueError, TypeError, AttributeError, IndexError, KeyError):
        return False


def audit_claim(program: Program, inputs: tuple[int, ...], claimed_output: int, fuel: int = 128) -> str:
    """Classify a claim about an unchanged program at a stated fuel bound."""
    if not _is_int(claimed_output) or claimed_output not in (0, 1):
        raise ValueError("claimed_output must be an integer bit")
    result = execute(program, inputs, fuel)
    if result.status == "fault":
        return "invalid_program"
    if result.status == "fuel_exhausted":
        return "unresolved"
    return "verified" if result.output == claimed_output else "refuted"
