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

`--simd-width` controls how far the generated table is padded. The default pads 1000 dimensions
to 1008 so the final 16-lane load fits. Entries beyond the generated dimension count are zero.
For a custom table, choose enough padding for the widest SIMD build you plan to use. The padding
width does not affect the requested coordinates. The Owen generator derives its bit-reversed
table from this header at compile time.

After writing the header, the script checks the first ten points in the first three dimensions
against reference values. A successful run ends with:

```console
Generated src/sobol/direction_numbers.hpp: 1000 dims (padded to 1008), 32 bits
  Verification PASSED
```

Keep the change to the generated header in its own commit, and mention the script version you
used — the file is checked in so consumers never need Python.
