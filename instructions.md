# Building and using the PL-dowker Python bindings

The basic setup: Maturin compiles the Rust code and installs the resulting native Python module into a Python virtual environment (venv).


## 1. Create a Python virtual environment

From the repository root, run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

The prompt should now start with `(.venv)`.

## 2. Install Maturin and NumPy

With the virtual environment active:

```powershell
python -m pip install maturin numpy
```

## 3. Compile and install PL-dowker

Run this from the repository root:

```powershell
maturin develop --release
```

This compiles the Rust library and installs `pl_dowker` into the active virtual
environment. After that you can use it just like any other package, like numpy for example. 

Important: Whenever the Rust source changes, again run

```powershell
maturin develop --release
```

## 4. The actual Rust code

All functions get exported from 'src/python.rs'. The exporting functions look like this:

```rust
#[pyfunction(signature = (splx, points, max_PH_dim=None))]
fn full_filtration_from_simplex(...){...}
```

The 'pyfunction(signature = (splx, points, max_PH_dim=None))' creates a python function with that signature, and also importantly, some default arguments. So here it sets max_PH_dim to None by default if you only feed it 2 arguments.


## 5. Python side

I added a file showcase.py that shows how the interface for all 6 functions work.

