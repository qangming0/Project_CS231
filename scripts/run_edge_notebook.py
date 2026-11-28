"""Execute the edge notebook sequentially in a fresh Jupyter kernel."""
from pathlib import Path
import argparse

import nbformat
from nbclient import NotebookClient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--notebook', default='CS231_Edge_KNN_Baseline.ipynb')
    args = parser.parse_args()
    path = Path(args.notebook).resolve()
    notebook = nbformat.read(path, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            cell.outputs = []
            cell.execution_count = None
    def started(cell, cell_index, **kwargs):
        print(f'Cell {cell_index}: {cell.cell_type}', flush=True)

    client = NotebookClient(notebook, timeout=600, kernel_name='python3', on_cell_start=started,
                            resources={'metadata': {'path': str(path.parent)}})
    try:
        client.execute()
    finally:
        # Keep errors visible if execution fails; never leave old cell outputs.
        nbformat.write(notebook, path)
    print(f'Executed all cells successfully: {path}')


if __name__ == '__main__':
    main()
