from __future__ import annotations

import unittest

from profiler.reduction import (
    CSV_FIELDS,
    ordered_rows,
    validate_surface,
)


def row(datatype: str, sm: int, sources: int, size: int) -> dict[str, str]:
    result = {field: "1" for field in CSV_FIELDS}
    result.update(
        {
            "datatype": datatype,
            "blocks": str(sm),
            "sources": str(sources),
            "reduction_bytes": str(size),
        }
    )
    return result


class ExecutorReduceProfileTests(unittest.TestCase):
    def test_final_order_has_increasing_bytes_per_group(self) -> None:
        rows = ordered_rows(
            (
                row("int32", 4, 2, 2048),
                row("float16", 2, 3, 2048),
                row("float16", 2, 2, 2048),
                row("float16", 2, 2, 1024),
                row("int32", 4, 2, 1024),
                row("float16", 2, 3, 1024),
            ),
            ("float16", "int32"),
        )
        self.assertEqual(
            [
                (
                    item["datatype"],
                    int(item["blocks"]),
                    int(item["sources"]),
                    int(item["reduction_bytes"]),
                )
                for item in rows
            ],
            [
                ("float16", 2, 2, 1024),
                ("float16", 2, 2, 2048),
                ("float16", 2, 3, 1024),
                ("float16", 2, 3, 2048),
                ("int32", 4, 2, 1024),
                ("int32", 4, 2, 2048),
            ],
        )
        validate_surface(
            rows,
            datatypes=("float16", "int32"),
            sms=(2, 4),
            sources=(2, 3),
            sizes=(1024, 2048),
            require_complete=False,
        )

    def test_duplicate_coordinate_is_rejected(self) -> None:
        rows = ordered_rows(
            (row("float16", 2, 2, 1024), row("float16", 2, 2, 1024)),
            ("float16",),
        )
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_surface(
                rows,
                datatypes=("float16",),
                sms=(2,),
                sources=(2,),
                sizes=(1024,),
                require_complete=True,
            )

    def test_incomplete_final_surface_is_rejected(self) -> None:
        rows = ordered_rows(
            (row("float16", 2, 2, 1024),),
            ("float16",),
        )
        with self.assertRaisesRegex(ValueError, "incomplete"):
            validate_surface(
                rows,
                datatypes=("float16",),
                sms=(2,),
                sources=(2,),
                sizes=(1024, 2048),
                require_complete=True,
            )


if __name__ == "__main__":
    unittest.main()
