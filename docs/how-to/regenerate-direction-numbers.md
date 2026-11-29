# Regenerate the direction numbers

`src/sobol/direction_numbers.hpp` is generated from Joe & Kuo's
[`new-joe-kuo-6.21201`](https://web.maths.unsw.edu.au/~fkuo/sobol/) file by
[`tools/generate_direction_numbers.py`](https://github.com/bsandham/sobol/blob/main/tools/generate_direction_numbers.py).
The checked-in header is reproduced byte for byte by:

```bash
python3 tools/generate_direction_numbers.py
```

That default is equivalent to:

```bash
python3 tools/generate_direction_numbers.py \
    --input  tools/new-joe-kuo-6.21201 \
    --output src/sobol/direction_numbers.hpp \
    --dims   1000 \
    --simd-width 16
```

`--simd-width` is the chunk width the table is padded to (16 → 1008 dimensions, so the last SIMD
chunk is never read out of bounds; padding rows are all zero). If you pad to a different width,
the header changes but the generated points do not: dimension values never depend on the SIMD
width of the table.

The script verifies the recurrence it parses against the Joe–Kuo file (`Verification PASSED`)
before writing, so a corrupt or truncated download fails loudly:

```console
Generated src/sobol/direction_numbers.hpp: 1000 dims (padded to 1008), 32 bits
  Verification PASSED
```

Keep the change to the generated header in its own commit, and mention the script version you
used — the file is checked in so consumers never need Python.
