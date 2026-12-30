import sys
from collections.abc import Iterable, Sequence


def count_islands(matrix: Sequence[Sequence[int]]) -> int:
    if not matrix:
        return 0

    n_cols = len(matrix[0])
    stride = n_cols + 1
    cells = bytearray(stride)
    for row_number, row in enumerate(matrix, start=1):
        if len(row) != n_cols:
            raise ValueError(f"row {row_number} has {len(row)} values, expected {n_cols}")
        if not set(row) <= {0, 1}:
            raise ValueError(f"row {row_number} contains values other than 0 and 1")
        cells.extend(row)
        cells.append(0)
    cells.extend(bytes(stride))

    islands = 0
    start = cells.find(1)
    while start != -1:
        islands += 1
        cells[start] = 0
        stack = [start]
        while stack:
            cell = stack.pop()
            for neighbour in (cell - stride, cell - 1, cell + 1, cell + stride):
                if cells[neighbour]:
                    cells[neighbour] = 0
                    stack.append(neighbour)

        start = cells.find(1, start + 1)

    return islands


def parse_map(lines: Iterable[str]) -> list[list[int]]:
    rows = (line.split() for line in lines if line.strip())

    header = next(rows, None)
    if header is None:
        raise ValueError("the input is empty")
    if len(header) != 2 or not all(value.isdecimal() for value in header):
        raise ValueError('the first line must hold two non-negative integers, "M N"')
    n_rows, n_cols = map(int, header)

    matrix = []
    for row_number in range(1, n_rows + 1 if n_cols else 1):
        row = next(rows, None)
        if row is None:
            raise ValueError(f"expected {n_rows} rows, got {row_number - 1}")
        if len(row) != n_cols:
            raise ValueError(f"row {row_number} has {len(row)} values, expected {n_cols}")
        if not set(row) <= {"0", "1"}:
            raise ValueError(f"row {row_number} contains values other than 0 and 1")
        matrix.append([int(value) for value in row])
    return matrix


def main() -> None:
    try:
        print(count_islands(parse_map(sys.stdin)))
    except ValueError as error:
        sys.exit(f"Invalid input: {error}")


if __name__ == "__main__":
    main()
