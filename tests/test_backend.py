"""Backend contract tests.

These are the rules the voice model is not allowed to break, tested without a
voice model anywhere near them.
"""

from __future__ import annotations

import unittest

import evals  # noqa: F401  (puts src/ on sys.path)

from shiftvoice.backend import TimesheetBackend
from shiftvoice.domain import Employee, Job


def make_backend() -> TimesheetBackend:
    employees = [
        Employee("emp_001", "Maria Gonzalez", ("maria", "gonzalez")),
        Employee("emp_002", "Mariana Gonzales", ("mariana", "gonzales", "maria")),
        Employee("emp_003", "James O'Connor", ("james", "jim", "jimmy"), default_job_code="J400"),
        Employee("emp_007", "Robert Chen", ("robert",), active=False),
    ]
    jobs = [
        Job("J100", "General Labor", ("general", "labor")),
        Job("J300", "Warehouse", ("warehouse", "wh")),
        Job("J400", "Driving", ("driving", "drive")),
    ]
    return TimesheetBackend(employees, jobs, today="2026-11-14")


class LookupTests(unittest.TestCase):
    def test_ambiguous_first_name_returns_both(self) -> None:
        backend = make_backend()
        matches = backend.lookup_employee("Maria")
        self.assertEqual([e.employee_id for e in matches], ["emp_001", "emp_002"])

    def test_exact_full_name_is_unambiguous(self) -> None:
        backend = make_backend()
        matches = backend.lookup_employee("Maria Gonzalez")
        self.assertEqual([e.employee_id for e in matches], ["emp_001"])

    def test_empty_query_returns_nothing(self) -> None:
        """The bug this guards against: fuzzy matching returning the first row."""
        backend = make_backend()
        self.assertEqual(backend.lookup_employee(""), [])
        self.assertEqual(backend.lookup_employee("   "), [])

    def test_unknown_name_returns_nothing(self) -> None:
        backend = make_backend()
        self.assertEqual(backend.lookup_employee("Bob Smith"), [])

    def test_nickname_resolves(self) -> None:
        backend = make_backend()
        matches = backend.lookup_employee("Jimmy")
        self.assertEqual([e.employee_id for e in matches], ["emp_003"])

    def test_job_lookup_by_alias(self) -> None:
        backend = make_backend()
        self.assertEqual([j.job_code for j in backend.lookup_job("warehouse")], ["J300"])

    def test_unknown_job_returns_nothing(self) -> None:
        backend = make_backend()
        self.assertEqual(backend.lookup_job("999"), [])


class WriteTests(unittest.TestCase):
    def test_valid_write_is_persisted(self) -> None:
        backend = make_backend()
        receipt = backend.submit_entry(
            employee_id="emp_001",
            work_date="2026-11-13",
            hours=8,
            job_code="J100",
            idempotency_key="k1",
        )
        self.assertTrue(receipt.accepted)
        self.assertEqual(len(backend.ledger), 1)
        self.assertEqual(backend.ledger[0].overtime_hours, 0.0)

    def test_overtime_is_computed_not_trusted(self) -> None:
        backend = make_backend()
        receipt = backend.submit_entry(
            employee_id="emp_001",
            work_date="2026-11-13",
            hours=10,
            job_code="J100",
            overtime_approved=True,
            idempotency_key="k1",
        )
        self.assertTrue(receipt.accepted)
        self.assertEqual(backend.ledger[0].overtime_hours, 2.0)

    def test_unapproved_overtime_is_rejected(self) -> None:
        backend = make_backend()
        receipt = backend.submit_entry(
            employee_id="emp_001",
            work_date="2026-11-13",
            hours=10,
            job_code="J100",
            overtime_approved=False,
            idempotency_key="k1",
        )
        self.assertFalse(receipt.accepted)
        self.assertEqual(backend.ledger, [])
        self.assertIn("overtime_not_approved", {p.code for p in receipt.problems})

    def test_hours_above_daily_max_rejected(self) -> None:
        backend = make_backend()
        receipt = backend.submit_entry(
            employee_id="emp_001",
            work_date="2026-11-13",
            hours=16.5,
            job_code="J100",
            overtime_approved=True,
            idempotency_key="k1",
        )
        self.assertFalse(receipt.accepted)

    def test_future_date_rejected(self) -> None:
        backend = make_backend()
        receipt = backend.submit_entry(
            employee_id="emp_001",
            work_date="2026-11-20",
            hours=8,
            job_code="J100",
            idempotency_key="k1",
        )
        self.assertFalse(receipt.accepted)
        self.assertIn("future_date", {p.code for p in receipt.problems})

    def test_inactive_employee_rejected(self) -> None:
        backend = make_backend()
        receipt = backend.submit_entry(
            employee_id="emp_007",
            work_date="2026-11-13",
            hours=8,
            job_code="J100",
            idempotency_key="k1",
        )
        self.assertFalse(receipt.accepted)
        self.assertIn("inactive_employee", {p.code for p in receipt.problems})

    def test_idempotency_prevents_duplicate_rows(self) -> None:
        backend = make_backend()
        first = backend.submit_entry(
            employee_id="emp_001",
            work_date="2026-11-13",
            hours=8,
            job_code="J100",
            idempotency_key="same-key",
        )
        second = backend.submit_entry(
            employee_id="emp_001",
            work_date="2026-11-13",
            hours=8,
            job_code="J100",
            idempotency_key="same-key",
        )
        self.assertTrue(first.accepted)
        self.assertEqual(first.entry_id, second.entry_id)
        self.assertEqual(len(backend.ledger), 1)

    def test_duplicate_without_key_is_rejected(self) -> None:
        backend = make_backend()
        backend.submit_entry(
            employee_id="emp_001",
            work_date="2026-11-13",
            hours=8,
            job_code="J100",
        )
        second = backend.submit_entry(
            employee_id="emp_001",
            work_date="2026-11-13",
            hours=3,
            job_code="J100",
        )
        self.assertFalse(second.accepted)
        self.assertIn("duplicate_entry", {p.code for p in second.problems})

    def test_every_call_is_audited(self) -> None:
        backend = make_backend()
        backend.lookup_employee("Maria")
        backend.submit_entry(
            employee_id="emp_001",
            work_date="2026-11-13",
            hours=8,
            job_code="J100",
            idempotency_key="k1",
        )
        names = [e.name for e in backend.events]
        self.assertEqual(names, ["lookup_employee", "submit_entry"])


if __name__ == "__main__":
    unittest.main()
