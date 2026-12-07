# streamlit-asteroid-scene

Locally bundled 3D asteroid visualization for Streamlit

## Local development

Build the frontend before installing the package. Streamlit loads the files in
`streamlit_asteroid_scene/frontend/build`, and each `js=` / `css=` glob must
match exactly one file there.

From the repository root:

```sh
cd components/streamlit-asteroid-scene/streamlit_asteroid_scene/frontend
npm ci
npm run build
```

Install the component from the repository root:

```sh
python -m pip install -e components/streamlit-asteroid-scene
```

While editing the frontend, run `npm run dev` in the frontend directory. That
runs Vite in watch mode. If an asset glob matches more than one file, run
`npm run clean` and build again.

## Usage instructions

```python
from streamlit_asteroid_scene import streamlit_asteroid_scene

streamlit_asteroid_scene(key="example-asteroid-scene")
```

## Build a wheel

To package this component for distribution:

1. Build the frontend with Vite (from the frontend directory):

   ```sh
   npm ci
   npm run build
   ```

2. Build the Python wheel using UV (from the component package root):
   ```sh
   uv build
   ```

This will create a `dist/` directory containing your wheel. The wheel includes the compiled frontend from `streamlit_asteroid_scene/frontend/build`.

### Requirements

- Python >= 3.10
- Node.js >= 24 (LTS)

### Expected output

- `dist/streamlit_asteroid_scene-0.0.1-py3-none-any.whl`
- If you run `uv run --with build python -m build` (without `--wheel`), you’ll also get an sdist: `dist/streamlit-asteroid-scene-0.0.1.tar.gz`
