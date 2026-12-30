# Counting islands

Counts the islands on an M x N map, where 1 is land and 0 is ocean.

Land cells belong to the same island when they touch horizontally or vertically. Diagonal contact does not count: the second and third test cases of the task give 3 and 2 islands only under this rule.

## Usage

The script needs Python 3.12 or newer and no other packages. It reads the map from standard input: a line with `M N`, then M rows of N values.


## Algorithm

The program scans the map for land. Each time it finds a land cell, it adds one to the count and turns the whole island into ocean, so that the island is not counted twice.

- Time: O(M x N). This is optimal, because every cell has to be read at least once.
- Memory: O(M x N). The map is copied into one byte per cell, and the input is not modified.
- Large islands: the fill uses an explicit stack, so it cannot hit recursion limit.
