import json
from pathlib import Path
import base64

NOTEBOOKS = [
    Path("new_ml (4).ipynb"),
    Path("new_ml (4).backup.ipynb"),
    Path("run_in_colab.ipynb"),
]

OUT = Path("research_figures")
OUT.mkdir(exist_ok=True)

image_count = 0

for notebook in NOTEBOOKS:
    if not notebook.exists():
        continue

    try:
        data = json.loads(notebook.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"Could not read {notebook}: {exc}")
        continue

    for cell_index, cell in enumerate(data.get("cells", [])):
        for output_index, output in enumerate(cell.get("outputs", [])):
            payload = output.get("data", {})

            for mime, extension in [
                ("image/png", "png"),
                ("image/jpeg", "jpg"),
                ("image/svg+xml", "svg"),
            ]:
                content = payload.get(mime)
                if not content:
                    continue

                if isinstance(content, list):
                    content = "".join(content)

                filename = (
                    f"{notebook.stem.replace(' ', '_')}"
                    f"_cell{cell_index}_output{output_index}.{extension}"
                )
                destination = OUT / filename

                if extension == "svg":
                    destination.write_text(content, encoding="utf-8")
                else:
                    destination.write_bytes(base64.b64decode(content))

                image_count += 1
                print("Exported:", destination)

print(f"\nDone. Exported {image_count} saved notebook images.")
print("Folder:", OUT.resolve())
