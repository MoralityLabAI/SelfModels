"""Execution certificates establish output claims under a fixed semantics."""

from dataclasses import replace
import json
import unittest
from unittest.mock import patch

from research.fdt_cat.program import (
    Execution, Instruction, MAX_CODE_LENGTH, MAX_FUEL, Program, Step,
    audit_claim, execute, verify_execution,
)


def const(bit: int, name: str = "constant") -> Program:
    return Program(name, (Instruction("CONST", bit), Instruction("HALT")))


class ProgramValidationTests(unittest.TestCase):
    def test_invalid_opcodes_and_operands(self):
        bad = [("EVAL", None), ("CONST", 2), ("CONST", True), ("XOR", -1),
               ("NOP", 0), ("HALT", False), ("INPUT", 64), ("INPUT", -1),
               ("INPUT", "0"), ("JMP", 256), ("JZ", False)]
        for op, arg in bad:
            with self.subTest(op=op, arg=arg), self.assertRaises(ValueError):
                Instruction(op, arg)

    def test_program_bounds_and_jump_validation(self):
        for code in [(), (Instruction("JMP", 1),), (Instruction("NOP"),) * (MAX_CODE_LENGTH + 1)]:
            with self.subTest(code_length=len(code)), self.assertRaises(ValueError):
                Program("bad", code)
        with self.assertRaises(ValueError):
            Program("mutable", [Instruction("HALT")])

    def test_rejects_malformed_inputs_and_fuel(self):
        for inputs in [(True,), (2,), (-1,), (0,) * 65, [0]]:
            with self.subTest(inputs=inputs), self.assertRaises(ValueError):
                execute(const(0), inputs)
        for fuel in [-1, True, 1.5, MAX_FUEL + 1]:
            with self.subTest(fuel=fuel), self.assertRaises(ValueError):
                execute(const(0), (), fuel)

    def test_names_do_not_change_instruction_identity(self):
        a, b = const(1, "a"), const(1, "b")
        self.assertEqual(a.digest, b.digest)
        self.assertNotEqual(a.as_dict()["name"], b.as_dict()["name"])
        self.assertTrue(verify_execution(b, (), execute(a, ())))

    def test_padding_changes_code_but_preserves_output(self):
        original = const(1)
        padded = Program("padded", (Instruction("NOP"),) + original.code)
        short, long = execute(original, ()), execute(padded, ())
        self.assertEqual(short.output, long.output)
        self.assertEqual(long.steps, short.steps + 1)
        self.assertNotEqual(original.digest, padded.digest)
        self.assertFalse(verify_execution(padded, (), short))


class MachineExecutionTests(unittest.TestCase):
    def test_truth_tables_for_bit_operations(self):
        for bit in (0, 1):
            for op, arg, expected in [("NOT", None, 1 - bit), ("XOR", 0, bit), ("XOR", 1, 1 - bit)]:
                program = Program("bit_op", (Instruction("INPUT", 0), Instruction(op, arg), Instruction("HALT")))
                result = execute(program, (bit,))
                self.assertEqual((result.status, result.output, result.steps), ("halted", expected, 3))
                self.assertTrue(verify_execution(program, (bit,), result))

    def test_conditional_jump_takes_both_paths(self):
        program = Program("branch", (
            Instruction("INPUT", 0), Instruction("JZ", 4), Instruction("CONST", 0),
            Instruction("JMP", 5), Instruction("CONST", 1), Instruction("HALT"),
        ))
        for bit in (0, 1):
            result = execute(program, (bit,))
            self.assertEqual(result.output, 1 - bit)
            self.assertTrue(verify_execution(program, (bit,), result))

    def test_halting_needs_fuel_for_halt_instruction(self):
        program = const(1)
        before, after = execute(program, (), 1), execute(program, (), 2)
        self.assertEqual((before.status, before.output), ("fuel_exhausted", None))
        self.assertEqual((after.status, after.output), ("halted", 1))
        self.assertTrue(verify_execution(program, (), before))
        self.assertTrue(verify_execution(program, (), after))

    def test_zero_fuel_receipt_is_unresolved(self):
        program = Program("immediate", (Instruction("HALT"),))
        result = execute(program, (), 0)
        self.assertEqual((result.status, result.steps, result.trace), ("fuel_exhausted", 0, ()))
        self.assertTrue(verify_execution(program, (), result))
        self.assertEqual(audit_claim(program, (), 0, 0), "unresolved")

    def test_loop_remains_unresolved_at_every_checked_bound(self):
        program = Program("loop", (Instruction("JMP", 0),))
        for fuel in (0, 1, 17, 100):
            result = execute(program, (), fuel)
            self.assertEqual(result.status, "fuel_exhausted")
            self.assertEqual(result.steps, fuel)
            self.assertTrue(verify_execution(program, (), result))
            self.assertEqual(audit_claim(program, (), 1, fuel), "unresolved")

    def test_missing_input_has_a_checked_fault_transition(self):
        program = Program("missing_input", (Instruction("INPUT", 1), Instruction("HALT")))
        result = execute(program, (0,))
        self.assertEqual((result.status, result.steps, result.fault), ("fault", 1, "input_out_of_range"))
        self.assertTrue(verify_execution(program, (0,), result))
        self.assertEqual(audit_claim(program, (0,), 0), "invalid_program")

    def test_fallthrough_fault_and_budget_boundary(self):
        program = Program("fallthrough", (Instruction("NOP"),))
        exhausted, fault = execute(program, (), 1), execute(program, (), 2)
        self.assertEqual(exhausted.status, "fuel_exhausted")
        self.assertEqual((fault.status, fault.fault, fault.steps), ("fault", "pc_out_of_range", 1))
        self.assertTrue(verify_execution(program, (), exhausted))
        self.assertTrue(verify_execution(program, (), fault))

    def test_serialization_is_json_ready(self):
        program = const(1)
        result = execute(program, ())
        parsed = json.loads(json.dumps({"program": program.as_dict(), "execution": result.as_dict()}))
        self.assertEqual(parsed["execution"]["output"], 1)
        self.assertEqual(parsed["program"]["sha256"], program.digest)


class CertificateAdversarialTests(unittest.TestCase):
    def setUp(self):
        self.program = Program("input_then_flip", (
            Instruction("INPUT", 0), Instruction("NOT"), Instruction("HALT"),
        ))
        self.inputs = (0,)
        self.receipt = execute(self.program, self.inputs)

    def rejects(self, receipt: Execution) -> None:
        self.assertFalse(verify_execution(self.program, self.inputs, receipt))

    def test_verifier_does_not_call_executor(self):
        with patch("research.fdt_cat.program.execute", side_effect=AssertionError("executor called")):
            self.assertTrue(verify_execution(self.program, self.inputs, self.receipt))

    def test_wrong_output_and_identity(self):
        self.rejects(replace(self.receipt, output=0))
        self.rejects(replace(self.receipt, output=True))
        self.rejects(replace(self.receipt, program_hash="0" * 64))
        self.rejects(replace(self.receipt, inputs=(1,)))
        self.assertFalse(verify_execution(const(1), self.inputs, self.receipt))
        self.assertFalse(verify_execution(self.program, (1,), self.receipt))

    def test_tampered_intermediate_state(self):
        trace = list(self.receipt.trace)
        trace[1] = replace(trace[1], register_after=0)
        self.rejects(replace(self.receipt, trace=tuple(trace)))
        trace = list(self.receipt.trace)
        trace[1] = replace(trace[1], register_before=1)
        self.rejects(replace(self.receipt, trace=tuple(trace)))

    def test_repeated_reordered_or_skipped_steps(self):
        original = self.receipt.trace
        for trace in [original + (original[-1],), (original[1], original[0], original[2]), original[1:]]:
            self.rejects(replace(self.receipt, trace=trace, steps=len(trace)))

    def test_step_after_halt_is_rejected_even_when_renumbered(self):
        extra = replace(self.receipt.trace[-1], index=4)
        self.rejects(replace(self.receipt, trace=self.receipt.trace + (extra,), steps=4))

    def test_empty_and_premature_success_are_rejected(self):
        self.rejects(replace(self.receipt, trace=(), steps=0))
        self.rejects(replace(self.receipt, trace=self.receipt.trace[:2], steps=2))
        self.rejects(replace(self.receipt, trace=self.receipt.trace[:2], steps=2, status="fuel_exhausted", output=None))

    def test_false_fuel_exhaustion_and_fault_are_rejected(self):
        self.rejects(replace(self.receipt, status="fuel_exhausted", output=None))
        self.rejects(replace(self.receipt, status="fault", output=None, fault="input_out_of_range"))
        self.rejects(replace(self.receipt, fuel=2))
        self.rejects(replace(self.receipt, steps=True))

    def test_instruction_metadata_tampering(self):
        trace = list(self.receipt.trace)
        trace[0] = replace(trace[0], op="CONST")
        self.rejects(replace(self.receipt, trace=tuple(trace)))
        trace = list(self.receipt.trace)
        trace[0] = replace(trace[0], arg=True)
        self.rejects(replace(self.receipt, trace=tuple(trace)))
        trace = list(self.receipt.trace)
        trace[2] = replace(trace[2], halted=1)
        self.rejects(replace(self.receipt, trace=tuple(trace)))

    def test_malformed_receipt_returns_false(self):
        for receipt in [None, {}, replace(self.receipt, trace=list(self.receipt.trace)),
                        replace(self.receipt, inputs=(False,)), replace(self.receipt, status=[]),
                        replace(self.receipt, fault=[])]:
            self.assertFalse(verify_execution(self.program, self.inputs, receipt))


class ClaimAuditTests(unittest.TestCase):
    def test_correct_opposite_and_unresolved_claims(self):
        program = const(1)
        self.assertEqual(audit_claim(program, (), 1), "verified")
        self.assertEqual(audit_claim(program, (), 0), "refuted")
        self.assertEqual(audit_claim(program, (), 0, 1), "unresolved")
        self.assertEqual(audit_claim(program, (), 1, 1), "unresolved")

    def test_invalid_claims_raise(self):
        for claim in (True, False, 2, -1, None, "1"):
            with self.subTest(claim=claim), self.assertRaises(ValueError):
                audit_claim(const(0), (), claim)


if __name__ == "__main__":
    unittest.main()
